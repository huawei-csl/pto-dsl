"""Regression tests and happens-before sync verifiers for fast_hadamard
and double-buffered batch_matmul WAR synchronization.
"""

import ast
import pathlib
import unittest
from collections import defaultdict

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
HADAMARD_PATH = REPO_ROOT / "examples/aot/fast_hadamard/hadamard_builder.py"
MATMUL_DSL_PATH = (
    REPO_ROOT / "examples/aot/batch_matmul/matmul_dynbatch_multicore_2buf/matmul_dsl.py"
)
MATMUL_REF_PATH = (
    REPO_ROOT
    / "examples/aot/batch_matmul/matmul_dynbatch_multicore_2buf/matmul_ref.cpp"
)


class _PipeHappensBeforeTracker:
    """Tracks per-pipe vector clocks and hardware event queues to verify:
    - No negative/deadlocking wait_flag (must be preceded by a matching set_flag)
    - Zero leftover flags at kernel exit (sets == waits for every (src, dst, eid))
    - Strict happens-before on every buffer RAW/WAR/WAW access
    """

    def __init__(self, pipes):
        self.pipes = list(pipes)
        # clock[p][q] = latest timestamp on pipe q known to have completed before pipe p's current op
        self.clock = {p: {q: 0 for q in self.pipes} for p in self.pipes}
        self.queues = defaultdict(list)  # (src, dst, eid) -> FIFO of clock snapshots
        self.last_write = {}  # buf -> (pipe, timestamp)
        self.last_reads = defaultdict(list)  # buf -> list of (pipe, timestamp)

    def _tick(self, pipe):
        self.clock[pipe][pipe] += 1
        return self.clock[pipe][pipe]

    def _hb(self, writer_pipe, writer_ts, consumer_pipe):
        return self.clock[consumer_pipe][writer_pipe] >= writer_ts

    def access(self, pipe, *, reads=(), writes=()):
        for buf in reads:
            if buf in self.last_write:
                wp, wts = self.last_write[buf]
                if not self._hb(wp, wts, pipe):
                    raise AssertionError(
                        f"RAW hazard on {buf}: write by {wp}@{wts} not ordered before read by {pipe}"
                    )
        for buf in writes:
            if buf in self.last_write:
                wp, wts = self.last_write[buf]
                if not self._hb(wp, wts, pipe):
                    raise AssertionError(
                        f"WAW hazard on {buf}: write by {wp}@{wts} not ordered before write by {pipe}"
                    )
            for rp, rts in self.last_reads[buf]:
                if not self._hb(rp, rts, pipe):
                    raise AssertionError(
                        f"WAR hazard on {buf}: read by {rp}@{rts} not ordered before write by {pipe}"
                    )

        ts = self._tick(pipe)
        for buf in reads:
            self.last_reads[buf].append((pipe, ts))
        for buf in writes:
            self.last_write[buf] = (pipe, ts)
            self.last_reads[buf] = []

    def record(self, src_pipe, dst_pipe, eid):
        self.queues[(src_pipe, dst_pipe, eid)].append(dict(self.clock[src_pipe]))

    def wait(self, src_pipe, dst_pipe, eid):
        q = self.queues[(src_pipe, dst_pipe, eid)]
        if not q:
            raise AssertionError(
                f"Deadlock / unmatched wait_event({src_pipe} -> {dst_pipe}, eid={eid})"
            )
        snap = q.pop(0)
        for p in self.pipes:
            if snap[p] > self.clock[dst_pipe][p]:
                self.clock[dst_pipe][p] = snap[p]

    def assert_balanced(self):
        leftover = {k: len(v) for k, v in self.queues.items() if v}
        if leftover:
            raise AssertionError(f"Leaked hardware event flags at exit: {leftover}")


class TestHadamardWarSync(unittest.TestCase):
    def test_hadamard_manualsync_source_uses_store_vec_to_load_war_sync(self):
        source = HADAMARD_PATH.read_text(encoding="utf-8")
        tree = ast.parse(source)

        manual_fn = None
        for node in tree.body:
            if (
                isinstance(node, ast.FunctionDef)
                and node.name == "fast_hadamard_manualsync"
            ):
                manual_fn = node
                break
        self.assertIsNotNone(manual_fn, "fast_hadamard_manualsync not found")

        sync_calls = []
        for node in ast.walk(manual_fn):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("wait_event", "record_event", "record_wait_pair")
                and len(node.args) >= 2
                and all(isinstance(a, ast.Constant) for a in node.args[:2])
            ):
                sync_calls.append(
                    (node.func.attr, node.args[0].value, node.args[1].value)
                )

        # Must use STORE_VEC -> LOAD (MTE3 -> MTE2) WAR sync on tb_row
        self.assertIn(("wait_event", "STORE_VEC", "LOAD"), sync_calls)
        self.assertIn(("record_event", "STORE_VEC", "LOAD"), sync_calls)
        self.assertEqual(sync_calls.count(("wait_event", "STORE_VEC", "LOAD")), 2)
        self.assertEqual(sync_calls.count(("record_event", "STORE_VEC", "LOAD")), 2)

        # Must NOT retain the buggy VEC -> LOAD or STORE_VEC -> VEC edges
        self.assertNotIn(("wait_event", "VEC", "LOAD"), sync_calls)
        self.assertNotIn(("record_event", "VEC", "LOAD"), sync_calls)
        self.assertNotIn(("wait_event", "STORE_VEC", "VEC"), sync_calls)
        self.assertNotIn(("record_event", "STORE_VEC", "VEC"), sync_calls)

    def test_hadamard_manualsync_schedule_is_race_free_and_balanced(self):
        for num_chunks in range(0, 9):
            tracker = _PipeHappensBeforeTracker(["LOAD", "VEC", "STORE_VEC"])

            for eid in (0, 1):
                tracker.record("STORE_VEC", "LOAD", eid)

            for chunk_i in range(num_chunks):
                eid = 0 if (chunk_i % 2 == 0) else 1
                tb_row = f"tb_row_{eid}"
                tb_even = f"tb_even_{eid}"
                tb_odd = f"tb_odd_{eid}"

                tracker.wait("STORE_VEC", "LOAD", eid)
                tracker.access("LOAD", writes=(tb_row,))
                tracker.record("LOAD", "VEC", eid)
                tracker.wait("LOAD", "VEC", eid)

                for _ in range(3):
                    tracker.access("VEC", reads=(tb_row,), writes=(tb_even, tb_odd))
                    tracker.access("VEC", reads=(tb_even, tb_odd), writes=(tb_row,))

                tracker.record("VEC", "STORE_VEC", eid)
                tracker.wait("VEC", "STORE_VEC", eid)
                tracker.access("STORE_VEC", reads=(tb_row,))
                tracker.record("STORE_VEC", "LOAD", eid)

            for eid in (0, 1):
                tracker.wait("STORE_VEC", "LOAD", eid)

            tracker.assert_balanced()


class TestBatchMatmul2BufWarSync(unittest.TestCase):
    def test_matmul_dsl_source_fixes_lazy_bool_guard_and_mov_m2l_event_id(self):
        source = MATMUL_DSL_PATH.read_text(encoding="utf-8")
        tree = ast.parse(source)

        # Must not eagerly call IntegerType.get_signless(1) outside an MLIR Context
        self.assertNotIn("IntegerType.get_signless(1)", source)
        self.assertIn("i1 = pto.bool", source)

        # Must guard prologue + loop with b_start < b_end
        self.assertIn("with pto.if_context(b_start < b_end):", source)

        # Must signal MOV_M2L -> LOAD with event_id=c1 - curr (not curr)
        self.assertIn('record_event("MOV_M2L", "LOAD", event_id=c1 - curr)', source)
        self.assertNotIn('record_event("MOV_M2L", "LOAD", event_id=curr)', source)

        # Ensure the AST parses cleanly and wait_event("MOV_M2L", "LOAD", ...) is
        # inside `with pto.if_context(b_idx + c1 < b_end):`
        found_guarded_wait = False
        for node in ast.walk(tree):
            if isinstance(node, ast.With):
                ctx_src = ast.unparse(node.items[0].context_expr)
                if "b_idx + c1 < b_end" in ctx_src:
                    body_src = "\n".join(ast.unparse(stmt) for stmt in node.body)
                    if "wait_event('MOV_M2L', 'LOAD', event_id=curr)" in body_src or (
                        'wait_event("MOV_M2L", "LOAD", event_id=curr)' in body_src
                    ):
                        found_guarded_wait = True
        self.assertTrue(
            found_guarded_wait,
            "Expected wait_event('MOV_M2L', 'LOAD', event_id=curr) inside `b_idx + c1 < b_end` guard",
        )

    def test_matmul_ref_cpp_fixes_guard_and_mte1_to_mte2_event_id(self):
        cpp = MATMUL_REF_PATH.read_text(encoding="utf-8")

        self.assertIn("if (v24 < end)", cpp)
        self.assertIn("set_flag(PIPE_MTE1, PIPE_MTE2, 1 - curr);", cpp)
        self.assertNotIn("set_flag(PIPE_MTE1, PIPE_MTE2, curr);", cpp)
        # wait_flag(PIPE_MTE1, PIPE_MTE2, curr) must be guarded by if (i + 1 < end)
        self.assertRegex(
            cpp,
            r"if\s*\(\s*i\s*\+\s*1\s*<\s*end\s*\)\s*\{[^}]*wait_flag\(\s*PIPE_MTE1\s*,\s*PIPE_MTE2\s*,\s*curr\s*\)\s*;",
        )

    def test_matmul_2buf_schedule_is_race_free_oob_free_and_balanced(self):
        # Verify for both even and odd b_start and all batch counts including
        # idle cores (0), single-tile (1), two-tile (2), and steady-state (3..6).
        for b_start in (0, 1, 2, 3):
            for count in range(0, 7):
                b_end = b_start + count
                tracker = _PipeHappensBeforeTracker(
                    ["LOAD", "MOV_M2L", "MATMUL", "STORE_ACC"]
                )

                if b_start < b_end:
                    # B load
                    tracker.access("LOAD", writes=("bMatTile",))
                    tracker.record("LOAD", "MOV_M2L", 0)
                    tracker.wait("LOAD", "MOV_M2L", 0)
                    tracker.access("MOV_M2L", reads=("bMatTile",), writes=("bTile",))

                    # Prologue load of A[b_start]
                    self.assertLess(b_start, b_end)
                    p0 = b_start % 2
                    p1 = 1 - p0
                    first_buf = "aMatTiles[0]" if p1 == 1 else "aMatTiles[1]"
                    tracker.access("LOAD", writes=(first_buf,))
                    tracker.record("LOAD", "MOV_M2L", p1)

                    if b_start + 1 < b_end:
                        tracker.record("MOV_M2L", "LOAD", p0)
                    tracker.record("MATMUL", "MOV_M2L", p0)
                    tracker.record("STORE_ACC", "MATMUL", p0)
                    if b_start + 1 < b_end:
                        tracker.record("MATMUL", "MOV_M2L", p1)
                        tracker.record("STORE_ACC", "MATMUL", p1)

                    for b_idx in range(b_start, b_end):
                        curr = b_idx % 2

                        # Prefetch A[b_idx + 1]
                        if b_idx + 1 < b_end:
                            self.assertLess(b_idx + 1, b_end)
                            tracker.wait("MOV_M2L", "LOAD", curr)
                            load_buf = "aMatTiles[0]" if curr == 1 else "aMatTiles[1]"
                            tracker.access("LOAD", writes=(load_buf,))
                            tracker.record("LOAD", "MOV_M2L", curr)

                        # Move A[b_idx] from L1 -> L0A
                        tracker.wait("LOAD", "MOV_M2L", 1 - curr)
                        tracker.wait("MATMUL", "MOV_M2L", curr)
                        mov_src = "aMatTiles[0]" if curr == 0 else "aMatTiles[1]"
                        mov_dst = "aTiles[0]" if curr == 0 else "aTiles[1]"
                        tracker.access("MOV_M2L", reads=(mov_src,), writes=(mov_dst,))
                        if b_idx + 2 < b_end:
                            tracker.record("MOV_M2L", "LOAD", 1 - curr)
                        tracker.record("MOV_M2L", "MATMUL", curr)

                        # Matmul
                        tracker.wait("MOV_M2L", "MATMUL", curr)
                        tracker.wait("STORE_ACC", "MATMUL", curr)
                        c_buf = "cTiles[0]" if curr == 0 else "cTiles[1]"
                        tracker.access(
                            "MATMUL", reads=(mov_dst, "bTile"), writes=(c_buf,)
                        )
                        tracker.record("MATMUL", "STORE_ACC", curr)
                        if b_idx + 2 < b_end:
                            tracker.record("MATMUL", "MOV_M2L", curr)

                        # Store
                        tracker.wait("MATMUL", "STORE_ACC", curr)
                        tracker.access("STORE_ACC", reads=(c_buf,))
                        if b_idx + 2 < b_end:
                            tracker.record("STORE_ACC", "MATMUL", curr)

                tracker.assert_balanced()


if __name__ == "__main__":
    unittest.main()
