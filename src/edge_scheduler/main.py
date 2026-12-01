"""Run a finite batch through the controller, real ONNX backends and monitor.

Run from the project root with PYTHONPATH=src python -m edge_scheduler.main.
Only the devices required by the selected scheduler are prepared.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import platform
import sys
import time

from .artifacts import mark_latest, new_run, runtime_packages
from .cli import (
    _nonnegative_seconds as _nonnegative_seconds,
    _positive_integer as _positive_integer,
    _positive_seconds as _positive_seconds,
    parse_args,
)
from .inference.precision import CUDA_CUDNN_CONV_ALGO_SEARCH

from .core.models import Device, Job
from .inference.cpu_backend import CPUBackend
from .inference.gpu_backend import GPUBackend
from .inference.model_registry import MODEL_REGISTRY, PROJECT_ROOT as PROJECT_ROOT
from .inference.verification import summarize_profile
from .monitoring.gpu_probe import GPUProbe
from .monitoring.monitoring_models import MEMORY_UNIT, WorkerRegistry
from .monitoring.resource_log import ResourceCSVLogger
from .monitoring.resource_monitor import ResourceMonitor
from .runtime.backend_adapter import MonitoredBackend
from .runtime.controller import Controller
from .runtime.live_display import LiveDisplay
from .runtime.metrics_collector import MetricsCollector
from .runtime.phase import Phase
from .runtime.run_results import summarize_jobs, summarize_resources, write_job_csv, write_json
from .runtime.schedulers import (
    BatchServiceTimeProfile,
    CpuOnlyScheduler,
    GpuOnlyScheduler,
    ResourceAwareScheduler,
    RoundRobinScheduler,
    ServiceTimeProfile,
)
from .workload.generator import generate_workload
from .workload.manifest import WorkloadManifest
from .workload.replay import replay_workload, summarize_replay, write_replay_csv


@dataclass
class Pipeline:
    """Runtime components owned by one pipeline execution."""
    controller: Controller
    monitor: ResourceMonitor
    logger: ResourceCSVLogger
    backends: dict[Device, MonitoredBackend]
    phase: Phase
    collector: MetricsCollector
    display: LiveDisplay | None = None
    backend_pools: dict[Device, tuple[MonitoredBackend, ...]] | None = None


def create_run_directory(args) -> Path:
    """Create a run directory and persist its initial environment/configuration."""
    directory = new_run(args.output_dir)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(run_id=directory.name, run_type="pipeline", schema_version=2,
                  started_at=datetime.now(timezone.utc).isoformat(),
                  workload="versioned manifest, deadline-based replay",
                  prepared_devices=([Device.CPU.value] if args.scheduler == "cpu-only" else
                                    [Device.GPU.value] if args.scheduler == "gpu-only" else
                                    [device.value for device in Device]), clock="time.monotonic",
                  memory_unit=MEMORY_UNIT, resource_scope="OS-visible CPU/RAM; whole-process RSS; whole selected GPU",
                  timing_scope="job timestamps exclude prepare/warmup; execution includes preprocessing, transfer and validation",
                  python=sys.version, platform=platform.platform(),
                  cuda_cudnn_conv_algo_search=getattr(
                      args, "cudnn_conv_algo_search", CUDA_CUDNN_CONV_ALGO_SEARCH
                  ),
                  packages=runtime_packages())
    write_json(directory / "config.json", config)
    mark_latest(directory, "pipeline", "running")
    return directory


def build_pipeline(args, directory: Path, *, model_ids: tuple[str, ...] | None = None) -> Pipeline:
    """Construct backends, scheduler, controller and monitoring components."""
    registry, phase = WorkerRegistry(), Phase()
    cudnn_algo = getattr(args, "cudnn_conv_algo_search", CUDA_CUDNN_CONV_ALGO_SEARCH)
    effective_models = (
        tuple(dict.fromkeys(getattr(args, "models", tuple(MODEL_REGISTRY))))
        if model_ids is None
        else tuple(dict.fromkeys(model_ids))
    )
    options = {"root": args.root, "warmup_runs": args.warmup,
               "intra_op_num_threads": args.threads, "device_id": args.device_id,
               "profile_dir": directory / "profiles" if args.profile else None,
               "use_tf32": args.cuda_tf32,
               "cudnn_conv_algo_search": cudnn_algo,
               "model_ids": effective_models}
    gpu_options = {
        **options,
        "batch_warmup_size": args.gpu_batch_size,
        "preprocess_workers": args.gpu_preprocess_workers,
        "gpu_mem_limit_mb": getattr(args, "gpu_mem_limit_mb", None),
        "cuda_arena_extend_strategy": getattr(args, "cuda_arena_extend_strategy", None),
    }
    backend_pools = {
        Device.CPU: (MonitoredBackend(CPUBackend(**options), registry, "cpu-0"),),
        Device.GPU: tuple(
            MonitoredBackend(GPUBackend(**gpu_options), registry, f"gpu-{index}")
            for index in range(args.gpu_workers)
        ),
    }
    backends = {device: members[0] for device, members in backend_pools.items()}
    policies = {"cpu-only": CpuOnlyScheduler, "gpu-only": GpuOnlyScheduler,
                "round-robin": RoundRobinScheduler}
    if args.scheduler == "resource-aware":
        service_profile = ServiceTimeProfile.from_file(args.service_profile)
        if (service_profile.cuda_tf32 is None
                or service_profile.cuda_cudnn_conv_algo_search is None
                or service_profile.packages is None):
            raise ValueError("legacy T11 profile lacks precision/runtime metadata; recalibrate with the current profiling CLI")
        if service_profile.cuda_tf32 != args.cuda_tf32:
            raise ValueError("T11 cuda_tf32 does not match pipeline --cuda-tf32; recalibrate or match the mode")
        if service_profile.cuda_cudnn_conv_algo_search != cudnn_algo:
            raise ValueError("T11 cuDNN algorithm search does not match the pipeline; recalibrate")
        current_packages = runtime_packages()
        mismatched = [name for name, value in current_packages.items()
                      if service_profile.packages.get(name) != value]
        if mismatched:
            raise ValueError("T11 runtime package versions do not match this pipeline: "
                             + ", ".join(mismatched) + "; recalibrate")
        batch_profile = None
        if args.gpu_batch_size > 1:
            batch_profile = BatchServiceTimeProfile.from_file(args.batch_service_profile)
            if batch_profile.cuda_tf32 != args.cuda_tf32:
                raise ValueError("batch profile cuda_tf32 does not match pipeline; recalibrate")
            if batch_profile.cuda_cudnn_conv_algo_search != cudnn_algo:
                raise ValueError("batch profile cuDNN algorithm search does not match pipeline; recalibrate")
            if batch_profile.packages != current_packages:
                raise ValueError("batch profile runtime package versions do not match this pipeline; recalibrate")
            if batch_profile.packages != service_profile.packages:
                raise ValueError("singleton and batch profiles use different runtime packages")
            if batch_profile.gpu_workers != args.gpu_workers:
                raise ValueError("batch profile GPU worker count does not match --gpu-workers")
            if batch_profile.preprocess_workers != args.gpu_preprocess_workers:
                raise ValueError("batch profile preprocessing worker count does not match --gpu-preprocess-workers")
            if batch_profile.batch_size != args.gpu_batch_size:
                raise ValueError("batch profile size does not match --gpu-batch-size")
        scheduler = ResourceAwareScheduler(
            service_profile,
            worker_counts={Device.CPU: 1, Device.GPU: args.gpu_workers},
            batch_profile=batch_profile,
            gpu_batch_size=args.gpu_batch_size,
            gpu_batch_wait_s=args.gpu_batch_wait_ms / 1000.0,
            adaptive_batch_wait=args.adaptive_gpu_batch_wait,
        )
    else:
        scheduler = policies[args.scheduler]()
    logger = collector = gpu_probe = monitor = None
    try:
        logger = ResourceCSVLogger(directory / "resources.csv")
        gpu_probe = GPUProbe(
            device_index=args.gpu_index,
            device_uuid=args.gpu_uuid,
            enabled=not args.no_gpu_telemetry,
        )
        if args.scheduler == "resource-aware" and args.gpu_batch_size > 1:
            gpu_probe.start()
            expected_hardware = batch_profile.hardware or {}
            expected_uuid = expected_hardware.get("uuid")
            actual_uuid = gpu_probe.metadata.get("uuid")
            expected_name = expected_hardware.get("name")
            actual_name = gpu_probe.metadata.get("name")
            if expected_uuid and actual_uuid and expected_uuid != actual_uuid:
                raise ValueError("batch profile GPU UUID does not match the selected GPU")
            if expected_name and actual_name and expected_name != actual_name:
                raise ValueError("batch profile GPU model does not match the selected GPU")
            if expected_uuid and not actual_uuid:
                raise ValueError("cannot verify batch profile GPU identity; enable GPU telemetry")
        collector = MetricsCollector(directory)
        controller = Controller(
            scheduler, backends, collector=collector, worker_backends=backend_pools,
            gpu_batch_size=args.gpu_batch_size,
            gpu_batch_wait_s=args.gpu_batch_wait_ms / 1000.0,
            adaptive_gpu_batch_wait=args.adaptive_gpu_batch_wait)
        monitor = ResourceMonitor(
            interval_s=args.monitor_interval, max_age_s=args.max_sample_age,
            gpu_probe=gpu_probe,
            worker_state_provider=registry.snapshot,
            worker_pool_state_provider=registry.snapshot_pools,
            queue_lengths_provider=controller.queues.queue_lengths,
            model_queue_stats_provider=controller.queues.model_queue_stats,
            phase_provider=phase.get, sink=logger,
        )
        controller.monitor = monitor
        display = LiveDisplay(collector, monitor, logger, phase, args.scheduler,
                              window_s=args.window, update_s=args.update) if args.live else None
    except BaseException as exc:
        cleanup_errors = []
        for component in (monitor, gpu_probe, collector, logger):
            if component is not None:
                try:
                    component.close()
                except Exception as cleanup_exc:
                    cleanup_errors.append(f"{type(cleanup_exc).__name__}: {cleanup_exc}")
        if cleanup_errors:
            note = "build_pipeline cleanup errors: " + "; ".join(cleanup_errors)
            if hasattr(exc, "add_note"):
                exc.add_note(note)
            else:
                setattr(exc, "cleanup_errors", tuple(cleanup_errors))
        raise
    return Pipeline(
        controller, monitor, logger, backends, phase, collector, display, backend_pools)


def create_jobs(args) -> list[Job]:
    """Create a fixed-size list of jobs from command-line options."""
    return [Job(f"job-{index + 1:06d}", args.models[index % len(args.models)], args.input)
            for index in range(args.jobs)]

def create_workload(args) -> WorkloadManifest:
    """Load a supplied workload manifest or generate a workload from options."""
    if args.manifest is not None:
        return WorkloadManifest.load(args.manifest)
    return generate_workload(count=args.jobs, models=tuple(args.models), input_ref=args.input,
                             pattern=args.workload_pattern, seed=args.seed, rate_jobs_s=args.rate,
                             burst_size=args.burst_size, burst_gap_s=args.burst_gap)


def _error(exc: BaseException) -> str:
    """Format an exception for inclusion in a run report."""
    return f"{type(exc).__name__}: {exc}"


def write_results(directory: Path, pipeline: Pipeline | None, report: dict) -> None:
    """Reconcile controller outcomes and persist run artifacts and summary metrics."""
    jobs = list(pipeline.controller.jobs.values()) if pipeline else []
    accepted, terminal = pipeline.controller.queues.reconcile() if pipeline else (0, 0)
    report["jobs"] = summarize_jobs(jobs, accepted, terminal)
    if pipeline:
        report["controller"] = pipeline.controller.diagnostics
        if isinstance(pipeline.controller.scheduler, ResourceAwareScheduler):
            import json
            decisions = pipeline.controller.scheduler.decisions
            (directory / "scheduler_decisions.jsonl").write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in decisions), encoding="utf-8")
            report["scheduler_decisions"] = len(decisions)
        if pipeline.controller.adaptive_gpu_batch_wait:
            import json
            batch_decisions = pipeline.controller.batch_wait_decisions
            (directory / "batch_wait_decisions.jsonl").write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in batch_decisions),
                encoding="utf-8")
            report["batch_wait_decisions"] = len(batch_decisions)
        report["monitor"] = pipeline.monitor.diagnostics
        report["logger"] = pipeline.logger.stats
        report["collector"] = pipeline.collector.stats
        report["collected_jobs"] = pipeline.collector.summary()
        if any(report["collected_jobs"][key] != report["jobs"][key]
               for key in ("accepted_jobs", "completed_jobs", "failed_jobs", "terminal_jobs")):
            report["errors"].append("collector and controller outcomes differ")
    else:
        write_job_csv(directory / "jobs.csv", jobs)
    write_json(directory / "summary.json", report)


def run_pipeline(args, directory: Path) -> dict:
    """Execute one workload and coordinate monitoring, reporting and cleanup."""
    report = {"status": "running", "run_directory": str(directory),
              "schema_version": 2, "memory_unit": MEMORY_UNIT,
              "requested_jobs": args.jobs, "errors": [], "interrupted": False}
    pipeline = None
    replay_records = []
    active_models: tuple[str, ...] = tuple(MODEL_REGISTRY)
    try:
        manifest = create_workload(args)
        manifest.save(directory / "workload.json")
        report["requested_jobs"] = len(manifest.items)
        report["manifest_sha256"] = manifest.sha256
        active_models = tuple(dict.fromkeys(item.model_id for item in manifest.items))
        report["prepared_models"] = list(active_models)
        pipeline = build_pipeline(args, directory, model_ids=active_models)
        pipeline.phase.set("prepare")
        pipeline.monitor.start()
        if pipeline.display:
            pipeline.display.start()
        if not pipeline.monitor.wait_for_sample(max(5.0, args.monitor_interval * 3)):
            raise RuntimeError(f"monitor produced no sample: {pipeline.monitor.diagnostics}")
        started = time.monotonic()
        pipeline.controller.start()
        report["prepare_s"] = time.monotonic() - started
        report["session_providers"] = {
            device.value: getattr(adapter.backend, "session_providers", {})
            for device, adapter in pipeline.backends.items()
        }
        report["backend_pool_sessions"] = {
            device.value: [
                getattr(adapter.backend, "session_providers", {})
                for adapter in members
            ]
            for device, members in (pipeline.backend_pools or {
                device: (adapter,) for device, adapter in pipeline.backends.items()
            }).items()
        }
        report["batch_session_providers"] = {
            device.value: getattr(adapter.backend, "batch_session_providers", {})
            for device, adapter in pipeline.backends.items()
        }
        report["backend_pool_batch_sessions"] = {
            device.value: [
                getattr(adapter.backend, "batch_session_providers", {})
                for adapter in members
            ]
            for device, members in (pipeline.backend_pools or {
                device: (adapter,) for device, adapter in pipeline.backends.items()
            }).items()
        }
        if args.require_gpu_metrics:
            sample = pipeline.monitor.read_sample()
            if sample.values["gpu_memory_total_mb"] is None:
                raise RuntimeError(f"VRAM telemetry required: {sample.errors}")
        pipeline.phase.set("workload")
        def pump():
            if pipeline.collector.stats["error"]:
                raise RuntimeError(pipeline.collector.stats["error"])
            pipeline.controller.dispatch_pending()
            pipeline.controller.drain_events()
        replay_workload(manifest, pipeline.controller.submit, pump,
                        on_record=replay_records.append)
        report["replay"] = summarize_replay(replay_records)
        if not pipeline.controller.wait_all(args.timeout):
            raise TimeoutError("workload timeout; draining accepted jobs before releasing resources")
    except KeyboardInterrupt:
        report["interrupted"] = True
        report["errors"].append("KeyboardInterrupt: stop requested")
    except Exception as exc:
        report["errors"].append(_error(exc))
    finally:
        try:
            write_replay_csv(directory / "replay.csv", replay_records)
        except Exception as exc:
            report["errors"].append(_error(exc))
        report["replay"] = summarize_replay(replay_records)
        if pipeline is not None:
            pipeline.phase.set("drain")
            pipeline.controller.request_shutdown()
            while True:
                try:
                    pipeline.controller.close(args.shutdown_timeout)
                    break
                except KeyboardInterrupt:
                    report["interrupted"] = True
                    report["errors"].append("KeyboardInterrupt: continuing graceful drain")
                except TimeoutError as exc:
                    message = _error(exc)
                    if message not in report["errors"]:
                        report["errors"].append(message)
                    report["status"] = "draining"
                    try:
                        write_results(directory, pipeline, report)
                    except Exception as write_error:
                        print(f"Could not save drain checkpoint: {_error(write_error)}", file=sys.stderr)
                    print("Shutdown timed out; saved unfinished jobs and retrying drain. "
                          "Native inference is not cancelled.", file=sys.stderr)
                except Exception as exc:
                    report["errors"].append(_error(exc))
                    break
            pipeline.phase.set("shutdown")
            components = ([pipeline.display] if pipeline.display else []) + [pipeline.monitor, pipeline.logger]
            for component in components:
                try:
                    component.close()
                except Exception as exc:
                    report["errors"].append(_error(exc))
            if args.profile:
                try:
                    report["profiles"] = {}
                    pools = pipeline.backend_pools or {
                        device: (adapter,) for device, adapter in pipeline.backends.items()
                    }
                    for device, members in pools.items():
                        worker_profiles = {}
                        for index, adapter in enumerate(members):
                            paths = getattr(adapter.backend, "profile_paths", {})
                            worker_profiles[f"worker_{index}"] = {
                                model: {"path": str(Path(path).relative_to(directory)),
                                        **summarize_profile(path)}
                                for model, path in paths.items()
                            }
                        report["profiles"][device.value] = (
                            worker_profiles["worker_0"] if len(members) == 1
                            else {"workers": worker_profiles}
                        )
                    if Device.GPU.value in pipeline.controller.diagnostics["active_devices"]:
                        gpu_profiles = report["profiles"]["gpu"]
                        worker_profiles = gpu_profiles.get("workers", {}).values() if "workers" in gpu_profiles else (gpu_profiles,)
                        for worker_profile in worker_profiles:
                            for model in active_models:
                                if not worker_profile.get(model, {}).get("cuda_compute_verified"):
                                    raise RuntimeError(f"no CUDA compute trace for {model}")
                                if args.gpu_batch_size > 1:
                                    batch_key = f"{model}_batch{args.gpu_batch_size}"
                                    if not worker_profile.get(batch_key, {}).get("cuda_compute_verified"):
                                        raise RuntimeError(
                                            f"no CUDA compute trace for {model} dedicated batch session")
                except Exception as exc:
                    report["errors"].append(_error(exc))
            try:
                report["resources"] = summarize_resources(directory / "resources.csv")
                report["resource_metadata"] = {"system": pipeline.monitor.system_probe.metadata,
                                               "gpu": pipeline.monitor.gpu_probe.metadata}
                if pipeline.monitor.diagnostics["sampler_error"] or pipeline.monitor.diagnostics["sink_error"]:
                    report["errors"].append("resource sampler or sink failed")
                if pipeline.logger.stats["error"] or pipeline.logger.stats["dropped_samples"]:
                    report["errors"].append("resource writer failed or dropped samples")
                for metric in ("cpu_load_pct", "ram_free_mb", "process_rss_mb"):
                    if not report["resources"]["metrics"].get(metric, {}).get("valid_samples"):
                        report["errors"].append(f"no valid resource samples: {metric}")
            except Exception as exc:
                report["errors"].append(_error(exc))
        write_results(directory, pipeline, report)
        stats = report["jobs"]
        if not stats["reconciled"] or stats["failed_jobs"]:
            report["errors"].append("jobs failed or terminal reconciliation failed")
        if not report["interrupted"] and stats["accepted_jobs"] != report["requested_jobs"]:
            report["errors"].append("not all requested jobs were accepted")
        report["status"] = "interrupted" if report["interrupted"] else "failed" if report["errors"] else "passed"
        write_json(directory / "summary.json", report)
        mark_latest(directory, "pipeline", report["status"])
    return report


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments, create the run directory and execute the pipeline."""
    args = parse_args(argv)
    try:
        directory = create_run_directory(args)
        print(f"Pipeline run: {directory}", flush=True)
        report = run_pipeline(args, directory)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(_error(exc), file=sys.stderr)
        return 1
    stats = report["jobs"]
    print(f"{report['status'].upper()}: accepted={stats['accepted_jobs']} "
          f"completed={stats['completed_jobs']} failed={stats['failed_jobs']} "
          f"unfinished={len(stats['unfinished_job_ids'])}")
    for message in report["errors"]:
        print(message, file=sys.stderr)
    return 130 if report["interrupted"] else 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
