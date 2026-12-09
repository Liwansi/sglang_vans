"""Opt-in, process-local host timestamps for the steady-decode benchmark."""

import csv
import socket
import threading
import time
from functools import wraps


class HostTiming:
    def __init__(self, scheduler, target):
        self.target = target
        self.steps = {}
        self.profile_steps = {}
        self.host = socket.gethostname()
        self.clock_offset = time.time_ns() - time.monotonic_ns()
        self._install(scheduler)

    def write(self, folder, rank):
        path = folder / f"host-timing-dp{rank}.csv"
        tmp = path.with_suffix(".partial")
        with tmp.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow((
                "host", "dp_rank", "forward_iter", "batch_size", "event",
                "monotonic_ns", "approx_unix_ns", "kv_requested_tokens",
                "kv_growing_requests", "thread_cpu_ns", "profile_step",
            ))
            for iteration, events in self.steps.items():
                for event, ts, cpu, tokens, growing in events:
                    writer.writerow((
                        self.host, rank, iteration, self.target, event, ts,
                        ts + self.clock_offset, tokens, growing, cpu,
                        self.profile_steps.get(iteration),
                    ))
        tmp.replace(path)

    def _install(self, scheduler):
        import torch.distributed as dist

        from sglang.srt.managers.overlap_utils import FutureMap
        from sglang.srt.managers.schedule_batch import ScheduleBatch
        from sglang.srt.managers.scheduler_components import dp_attn
        from sglang.srt.managers.scheduler_components.batch_result_processor import (
            SchedulerBatchResultProcessor,
        )
        from sglang.srt.mem_cache import allocation
        from sglang.srt.speculative import dflash_info_v2
        from sglang.srt.utils import is_npu

        thread = threading.local()
        pending = None
        before_select = None

        def mark(events, name, tokens=None, growing=None):
            events.append((name, time.monotonic_ns(), time.thread_time_ns(), tokens, growing))

        def wrap(owner, name, label=None, *, within=None):
            # These functions also run outside the benchmark batch and some are
            # shared with other collectives. Only mark the selected call path.
            original = getattr(owner, name)

            @wraps(original)
            def timed(*args, **kwargs):
                events = getattr(thread, "events", None)
                if events is None or (within and thread.scope != within):
                    return original(*args, **kwargs)
                stage = label(*args, **kwargs) if callable(label) else (label or name)
                previous = thread.scope
                thread.scope = name
                mark(events, stage + "_enter")
                try:
                    return original(*args, **kwargs)
                finally:
                    mark(events, stage + "_exit")
                    thread.scope = previous

            setattr(owner, name, timed)

        allocate = dflash_info_v2.alloc_for_spec_decode

        @wraps(allocate)
        def alloc(*args, num_needed_tokens, **kwargs):
            events = getattr(thread, "events", None)
            if events is None:
                return allocate(*args, num_needed_tokens=num_needed_tokens, **kwargs)
            # Only touch existing CPU mirrors. Take the timer after extracting
            # the counts so that this bookkeeping is outside the allocator span.
            growing = 0
            if num_needed_tokens:
                cur = kwargs["cur_kv_lens_cpu"].tolist()
                nxt = kwargs["nxt_kv_lens_cpu"].tolist()
                growing = sum(n > c for c, n in zip(cur, nxt, strict=True))
            previous = thread.scope
            thread.scope = "spec_alloc"
            mark(events, "alloc_for_spec_decode_enter", num_needed_tokens, growing)
            try:
                return allocate(*args, num_needed_tokens=num_needed_tokens, **kwargs)
            finally:
                mark(events, "alloc_for_spec_decode_exit")
                thread.scope = previous

        ingest = scheduler.ingest_requests
        select = scheduler.get_next_batch_to_run
        run = scheduler.run_batch
        process_decode = SchedulerBatchResultProcessor.process_batch_result_decode

        @wraps(ingest)
        def ingest_requests(worker, *args, **kwargs):
            nonlocal before_select
            before_select = []
            mark(before_select, "ingest_requests_enter")
            result = ingest(worker, *args, **kwargs)
            mark(before_select, "ingest_requests_exit")
            return result

        @wraps(select)
        def select_batch(worker, *args, **kwargs):
            nonlocal before_select, pending
            pending = None
            thread.events = events = before_select if before_select is not None else []
            before_select = None
            thread.scope = "select"
            mark(events, "select_enter")
            try:
                plan = select(worker, *args, **kwargs)
            finally:
                thread.events = None
            mark(events, "select_exit")
            batch = plan.batch_to_run
            if (batch is not None and batch.forward_mode.is_decode()
                    and len(batch.reqs) == self.target
                    and all(r.rid.startswith("bench-") for r in batch.reqs)):
                pending = (batch, events)
            return plan

        @wraps(run)
        def run_batch(worker, batch, *args, **kwargs):
            nonlocal pending
            if pending is None or pending[0] is not batch:
                return run(worker, batch, *args, **kwargs)
            _, events = pending
            pending = None
            thread.events = events
            thread.scope = "launch"
            mark(events, "run_batch_enter")
            try:
                result = run(worker, batch, *args, **kwargs)
            finally:
                thread.events = None
            mark(events, "run_batch_exit")
            # run_batch assigns the iteration; overlap later processes a copy.
            self.steps[batch.forward_iter] = events
            return result

        @wraps(process_decode)
        def process_result(processor, batch, result):
            events = self.steps.get(batch.forward_iter)
            if events is None:
                return process_decode(processor, batch, result)
            mark(events, "process_decode_result_enter")
            try:
                return process_decode(processor, batch, result)
            finally:
                mark(events, "process_decode_result_exit")

        scheduler.ingest_requests = ingest_requests
        scheduler.get_next_batch_to_run = select_batch
        scheduler.run_batch = run_batch
        SchedulerBatchResultProcessor.process_batch_result_decode = process_result
        wrap(scheduler, "update_running_batch")
        for name in ("filter_batch", "check_decode_mem", "maybe_evict_swa"):
            wrap(ScheduleBatch, name)
        wrap(dflash_info_v2.DFlashDraftInputV2, "prepare_for_decode")
        dflash_info_v2.alloc_for_spec_decode = alloc
        for name in ("get_last_loc", "assign_req_to_token_pool_func"):
            wrap(allocation, name, within="spec_alloc")

        def sync_phase(adapter, batch, need_sync=None):
            return "candidate_mlp_sync" if need_sync is None else "selected_mlp_sync"

        wrap(dp_attn.SchedulerDPAttnAdapter, "maybe_prepare_mlp_sync_batch", sync_phase)
        wrap(dp_attn, "exchange_sync_rows")
        for owner, name in (
            (dist, "gather"),
            (dist, "broadcast"),
            (dp_attn, "all_gather_single"),
        ):
            wrap(owner, name, within="exchange_sync_rows")
        wrap(FutureMap, "resolve_seq_lens_cpu")

        if is_npu():
            from sglang.srt.hardware_backend.npu.dsv4 import dsv4_allocator
            from sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend import (
                NPUCudaGraphBackend,
            )
            from sglang.srt.model_executor.runner.metadata_glue_graph import MetadataGlueGraph
            from sglang.srt.speculative.dspark_components import dspark_worker_v2
            from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockProposer

            def graph_role(backend, *args, **kwargs):
                runner = backend._decode_runner
                if runner is None:
                    return "npu_graph_replay"
                return (
                    "draft_graph_replay"
                    if runner.model_runner.is_draft_worker
                    else "target_graph_replay"
                )

            for name in ("alloc_paged_token_slots_extend", "maybe_write_dsv4_extend"):
                wrap(dsv4_allocator, name, within="spec_alloc")
            wrap(dspark_worker_v2, "alloc_verify_window")
            wrap(DraftBlockProposer, "propose", "draft_propose")
            wrap(dspark_worker_v2.DSparkWorkerV2, "_stage_target_verify_metadata")
            wrap(MetadataGlueGraph, "replay", "metadata_glue_replay")
            wrap(MetadataGlueGraph, "run", "metadata_glue_run")
            wrap(NPUCudaGraphBackend, "replay", graph_role)
