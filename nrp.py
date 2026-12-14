#!/usr/bin/env python3
import argparse
import os
from pathlib import Path
import re
import shlex
import sys

import yaml

from riddle.cli import (
    METHODS, DEFAULT_METHODS, SCENARIOS, seeds, positive, method_name, add_seed_argument,
    validate_witness_continuation, background_workers,
)
from riddle.storage import atomic_write
from riddle.resume import add_resume_options

ROOT = Path(__file__).resolve().parent
PYTHON = "/opt/conda/bin/python"

GPU_TYPES = {
    "a100": ("nvidia.com/a100", None),
    "l40": ("nvidia.com/gpu", "NVIDIA-L40"),
    "l40s": ("nvidia.com/gpu", "NVIDIA-L40S"),
    "l4": ("nvidia.com/gpu", "NVIDIA-L4"),
    "a40": ("nvidia.com/a40", None),
    "rtxa6000": ("nvidia.com/rtxa6000", None),
    "rtx8000": ("nvidia.com/rtx8000", None),
    "rtx3090": ("nvidia.com/gpu", "NVIDIA-GeForce-RTX-3090"),
    "rtx4090": ("nvidia.com/gpu", "NVIDIA-GeForce-RTX-4090"),
    "h100": ("nvidia.com/h100", None),
    "h200": ("nvidia.com/h200", None),
}

A100_MIN_MEMORY_MB = "40000"
A100_PCIE_80GB_PRODUCTS = (
    "NVIDIA-A100-80GB-PCIe",
    "NVIDIA-A100-PCIE-80GB",
)
A100_SXM4_80GB_PRODUCTS = ("NVIDIA-A100-SXM4-80GB",)

def setup_runtime():
    spec = yaml.safe_load((ROOT / "config/nrp/jupyter.yaml").read_text())["spec"]
    image = next(c["image"] for c in spec["containers"] if c["name"] == "jupyter")
    return image, spec.get("imagePullSecrets", []), spec.get("nodeSelector", {}).get("topology.kubernetes.io/region")


def job(args):
    if "lacathode" in args.methods:
        from external.lacathode_utils.pipeline import run_settings

        run_settings(1, getattr(args, "epochs", None),
                     getattr(args, "lacathode_background", "independent"))
    if "ranode" in args.methods:
        fits, epochs = getattr(args, "fits", None), getattr(args, "epochs", None)
        if fits is not None and not 1 <= fits <= 20:
            raise ValueError("R-ANODE --fits must be between 1 and 20")
        if epochs is not None and epochs < 10:
            raise ValueError("R-ANODE --epochs must be at least 10 for checkpoint ensembling")
    default_image, default_secrets, default_region = setup_runtime()
    image = args.image or default_image
    region = getattr(args, "region", None) or default_region
    if region and (not re.fullmatch(r"[a-z0-9]([-a-z0-9]*[a-z0-9])?", region) or len(region) > 63):
        raise ValueError("Use a valid Kubernetes region label value for --region")
    excluded_nodes = list(dict.fromkeys(getattr(args, "exclude_node", None) or []))
    for node in excluded_nodes:
        if len(node) > 253 or not re.fullmatch(r"[a-z0-9]([-a-z0-9]*[a-z0-9])?(\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*", node):
            raise ValueError(f"Invalid Kubernetes node name for --exclude-node: {node!r}")
    if not re.fullmatch(r"[^\s@]+/[^\s@]+@sha256:[0-9a-f]{64}", image):
        raise ValueError("Provide an immutable registry/image@sha256:<64 hex digits> reference")
    if not re.fullmatch("[a-z0-9]([-a-z0-9]*[a-z0-9])?", args.name) or len(args.name) > 63:
        raise ValueError("Use a Kubernetes-compatible job name of at most 63 characters")
    command = [
        PYTHON,
        "run.py",
        getattr(args, "workflow", "run"),
        "--methods",
        *args.methods,
        "--data",
        str(getattr(args, "data", None) or ("data/injection_scan" if getattr(args, "workflow", "run") == "scan" else "data/lhco")),
        "--output",
        str(getattr(args, "results", None) or ("results/injection_scan" if getattr(args, "workflow", "run") == "scan" else "results")),
        "--device",
        "cuda:0",
        "--config",
        str(getattr(args, "config", "config/settings.yaml")),
        "--workers",
        str(args.workers),
        "--scan-bg-workers",
        str(background_workers(args)),
        "--io-workers",
        str(args.io_workers),
        "--verify-workers",
        str(getattr(args, "verify_workers", 8)),
        "--torch-threads",
        str(args.torch_threads),
        "--mps",
        args.mps,
        "--resume",
        "--verbose",
        str(getattr(args, "verbose", 1)),
    ]
    if getattr(args, "workflow", "run") == "scan":
        if getattr(args, "seeds", None) is not None:
            command.extend(["--seed", *map(str, args.seeds)])
        if getattr(args, "signal_events", None) is not None:
            command.extend(["--signal-events", ",".join(map(str, args.signal_events))])
        command.extend(["--population-config", args.population_config])
        if not args.scan_reuse:
            command.append("--no-scan-reuse")
        if args.reuse_results:
            command.extend(["--reuse-results", *args.reuse_results])
    else:
        command.extend(["--scenarios", *args.scenarios, "--seed", *map(str, args.seeds or [42])])
    for option in ("resume_across_code_change", "resume_across_device_change"):
        if getattr(args, option, False):
            command.append("--" + option.replace("_", "-"))
    if getattr(args, "score_sidebands_only", False):
        if any(method not in ("riddle", "iad", "supervised") for method in args.methods):
            raise ValueError("--score-sidebands-only supports RIDDLE, IAD and Supervised")
        command.append("--score-sidebands-only")
    if getattr(args, "checkpoint_trends", False):
        command.append("--checkpoint-trends")
    if getattr(args, "backfill_checkpoint_scores", False):
        if any(m not in ("riddle", "iad", "supervised") for m in args.methods) or args.score_sidebands_only:
            raise ValueError("Checkpoint backfill requires native witness methods")
        command.extend(["--backfill-checkpoint-scores", "--rescore-workers", str(args.rescore_workers)])
        for option in ("last_epoch", "extend_witness_to"):
            value = getattr(args, option, None)
            if value is not None:
                command.extend(["--" + option.replace("_", "-"), str(value)])
        if args.checkpoint_archive:
            command.extend(["--checkpoint-archive", *args.checkpoint_archive])
    elif not getattr(args, "rescore_from", None) and any(getattr(args, k, None) for k in ("last_epoch", "checkpoint_archive")):
        raise ValueError("Exact-epoch and archive options require --backfill-checkpoint-scores or --rescore-from")
    elif getattr(args, "extend_witness_to", None):
        validate_witness_continuation(args)
        command.extend(["--extend-witness-to", str(args.extend_witness_to)])
    elif getattr(args, "rescore", False) or getattr(args, "rescore_from", None):
        option = "--rescore" if getattr(args, "rescore", False) else "--rescore-from"
        if getattr(args, "rescore", False) and getattr(args, "rescore_from", None):
            raise ValueError("--rescore and --rescore-from are mutually exclusive")
        if any(method not in ("riddle", "iad", "supervised") for method in args.methods) or getattr(args, "score_sidebands_only", False):
            raise ValueError(f"{option} requires methods riddle/iad/supervised and no --score-sidebands-only")
        if getattr(args, "rescore", False):
            command.append("--rescore")
        else:
            source = Path(os.path.normpath(os.path.join("/shared/work/RIDDLE", str(args.rescore_from))))
            default_results = "results/injection_scan" if getattr(args, "workflow", "run") == "scan" else "results"
            destination = Path(os.path.normpath(os.path.join("/shared/work/RIDDLE", str(args.results or default_results))))
            if source.is_relative_to(destination) or destination.is_relative_to(source):
                raise ValueError("--rescore-from and --results must be separate and nonoverlapping")
            command.extend(["--rescore-from", str(args.rescore_from)])
            if getattr(args, "last_epoch", None):
                command.extend(["--last-epoch", str(args.last_epoch)])
            if getattr(args, "checkpoint_archive", None):
                command.extend(["--checkpoint-archive", *args.checkpoint_archive])
        command.extend(["--rescore-workers", str(getattr(args, "rescore_workers", 1))])
    elif getattr(args, "rescore_workers", 1) != 1:
        raise ValueError("--rescore-workers requires --rescore or --rescore-from")
    if not getattr(args, "sideband_scoring", True):
        command.append("--no-sideband-scoring")
    command.extend(["--sideband-reference-events", str(getattr(args, "sideband_reference_events", 65536))])
    for key in ("fits", "epochs"):
        value = getattr(args, key, None)
        if value is not None:
            command.extend(["--" + key, str(value)])
    from riddle.options import FEATURES
    for name in FEATURES:
        if getattr(args, name, None) is not None:
            command.append("--" + ("" if getattr(args, name) else "no-") + name.replace("_", "-"))
    if getattr(args, "mass_conditioning", None) is not None:
        command.append("--" + ("" if args.mass_conditioning else "no-") + "mass-conditioning")
    if getattr(args, "background_correction", None) is not None:
        command.extend(["--background-correction", args.background_correction])
    if "lacathode" in args.methods:
        command.extend(["--lacathode-background", getattr(args, "lacathode_background", "independent")])
    if "ranode" in args.methods:
        command.extend(["--ranode-config", str(getattr(args, "ranode_config", "external/ranode_utils/ranode.yaml"))])
    script = "\n".join(
        [
            "set -Eeuo pipefail",
            "cd /shared/work/RIDDLE",
            f"{PYTHON} -m external.ranode_utils.runtime --require-cuda" if args.methods == ["ranode"] else f"{PYTHON} scripts/nrp_runtime.py --require-cuda",
            "nvidia-smi",
            "exec " + shlex.join(command),
        ]
    )
    gpu = getattr(args, "gpu", "a100").lower()
    if gpu not in GPU_TYPES:
        raise ValueError(f"Unknown GPU {gpu!r}; choose from {', '.join(GPU_TYPES)}")
    gpu_resource, gpu_product = GPU_TYPES[gpu]
    resource = {"cpu": "8", "memory": "24Gi", gpu_resource: 1}
    if "lacathode" in args.methods:
        selected_seeds = getattr(args, "seeds", None)
        cases = len(selected_seeds or [42])
        if getattr(args, "workflow", "run") == "scan":
            strengths = getattr(args, "signal_events", None)
            cases = cases * len(strengths) if strengths and selected_seeds else args.workers
        concurrent = min(args.workers, cases)
        resource.update(cpu=str(max(8, concurrent * args.torch_threads)),
                        memory=f"{max(24, 8 * concurrent)}Gi")
    result = {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": args.name},
        "spec": {
            "backoffLimit": 4,
            "template": {
                "spec": {
                    "priorityClassName": "owner-no-preempt",
                    "restartPolicy": "Never",
                    "terminationGracePeriodSeconds": 120,
                    "automountServiceAccountToken": False,
                    "nodeSelector": {
                        "kubernetes.io/arch": "amd64",
                    },
                    "securityContext": {
                        "runAsUser": 1000,
                        "runAsGroup": 100,
                        "fsGroup": 100,
                        "fsGroupChangePolicy": "OnRootMismatch",
                    },
                    "containers": [
                        {
                            "name": "campaign",
                            "image": image,
                            "imagePullPolicy": "IfNotPresent",
                            "terminationMessagePolicy": "FallbackToLogsOnError",
                            "command": ["/bin/bash", "-lc"],
                            "args": [script],
                            "env": [
                                {"name": k, "value": v}
                                for k, v in {
                                    "PYTHONUNBUFFERED": "1",
                                    "PYTHONDONTWRITEBYTECODE": "1",
                                    "PYTHONNOUSERSITE": "1",
                                    "RIDDLE_JOB_NAME": args.name,
                                    "MPLCONFIGDIR": f"/shared/work/RIDDLE/.cache/{args.name}/matplotlib",
                                    "XDG_CACHE_HOME": f"/shared/work/RIDDLE/.cache/{args.name}",
                                }.items()
                            ] + [{"name": "RIDDLE_NODE_NAME", "valueFrom": {
                                "fieldRef": {"fieldPath": "spec.nodeName"},
                            }}],
                            "resources": {"requests": resource, "limits": resource},
                            "volumeMounts": [
                                {"name": "shared", "mountPath": "/shared"},
                            ],
                        }
                    ],
                    "volumes": [
                        {"name": "shared", "persistentVolumeClaim": {"claimName": "riddle-shared"}},
                    ],
                }
            },
        },
    }
    pod_spec = result["spec"]["template"]["spec"]
    if region:
        pod_spec["nodeSelector"]["topology.kubernetes.io/region"] = region
    if gpu == "a100":
        pod_spec["affinity"] = {
            "nodeAffinity": {
                "requiredDuringSchedulingIgnoredDuringExecution": {
                    "nodeSelectorTerms": [
                        {
                            "matchExpressions": [
                                {
                                    "key": "nvidia.com/gpu.memory",
                                    "operator": "Gt",
                                    "values": [A100_MIN_MEMORY_MB],
                                }
                            ]
                        }
                    ]
                },
                "preferredDuringSchedulingIgnoredDuringExecution": [
                    {
                        "weight": 100,
                        "preference": {
                            "matchExpressions": [
                                {
                                    "key": "nvidia.com/gpu.product",
                                    "operator": "In",
                                    "values": list(A100_PCIE_80GB_PRODUCTS),
                                }
                            ]
                        },
                    },
                    {
                        "weight": 50,
                        "preference": {
                            "matchExpressions": [
                                {
                                    "key": "nvidia.com/gpu.product",
                                    "operator": "In",
                                    "values": list(A100_SXM4_80GB_PRODUCTS),
                                }
                            ]
                        },
                    },
                ],
            }
        }
    elif gpu_product is not None:
        pod_spec["nodeSelector"]["nvidia.com/gpu.product"] = gpu_product
    if excluded_nodes:
        affinity = pod_spec.setdefault("affinity", {}).setdefault("nodeAffinity", {})
        required = affinity.setdefault("requiredDuringSchedulingIgnoredDuringExecution", {})
        for term in required.setdefault("nodeSelectorTerms", [{}]):
            term.setdefault("matchFields", []).extend(
                {"key": "metadata.name", "operator": "NotIn", "values": [node]}
                for node in excluded_nodes
            )
    secrets = [dict(item) for item in default_secrets]
    for name in getattr(args, "image_pull_secret", None) or []:
        if not re.fullmatch(r"[a-z0-9]([-a-z0-9.]*[a-z0-9])?", name) or len(name) > 253:
            raise ValueError("Use a Kubernetes-compatible image-pull secret name")
        if {"name": name} not in secrets:
            secrets.append({"name": name})
    if secrets:
        result["spec"]["template"]["spec"]["imagePullSecrets"] = secrets
    return result


def pin_image(image):
    if not re.fullmatch(r"[^\s@]+/[^\s@]+@sha256:[0-9a-f]{64}", image):
        raise ValueError("Provide an immutable registry/image@sha256:<64 hex digits> reference")
    path = ROOT / "config/nrp/jupyter.yaml"
    if path.is_symlink():
        raise ValueError("Refusing to replace a symbolic-link runtime configuration")
    metadata = path.stat()
    original = path.read_text()
    spec = yaml.safe_load(original)["spec"]
    containers = {c["name"]: c for key in ("containers", "initContainers") for c in spec.get(key, [])}
    names = ("jupyter", "initialize-shared-storage")
    if any(name not in containers for name in names):
        raise ValueError("Unrecognized Jupyter runtime containers; refusing to change the configuration")
    updated = original
    for previous in {containers[name]["image"] for name in names}:
        updated = updated.replace("image: " + previous, "image: " + image)
    actual = yaml.safe_load(updated)["spec"]
    expected = yaml.safe_load(original)["spec"]
    for key in ("containers", "initContainers"):
        for container in expected.get(key, []):
            if container["name"] in names:
                container["image"] = image
    if actual != expected:
        raise ValueError("Image update would change unrelated configuration")
    def write(temporary):
        temporary.write_text(updated)
        os.chmod(temporary, metadata.st_mode & 0o777)
        if os.geteuid() == 0:
            os.chown(temporary, metadata.st_uid, metadata.st_gid)
    atomic_write(path, write)
    print(f"[PASS] Pinned Jupyter and batch runtime to {image}")


def main(argv=None):
    p = argparse.ArgumentParser(description="Generate an NRP GPU job or pin its runtime image; does not submit jobs",
                                allow_abbrev=False)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--name")
    action.add_argument("--pin-image", help="Save a built image digest in config/nrp/jupyter.yaml")
    p.add_argument("--methods", nargs="+", type=method_name, choices=METHODS, default=list(DEFAULT_METHODS))
    p.add_argument("--workflow", choices=("run", "scan"), default="run")
    p.add_argument("--signal-events", type=seeds, help="Scan total signal counts, e.g. 1000,667")
    p.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=["signal_injection"])
    add_seed_argument(p, default=None)
    p.add_argument("--config", default="config/settings.yaml", help="Settings path inside the job")
    p.add_argument("--population-config", default="config/populations.yaml", help="Shared population settings for scans")
    p.add_argument("--scan-reuse", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--reuse-results", nargs="+", help="Result roots containing compatible completed work")
    p.add_argument("--ranode-config", default="external/ranode_utils/ranode.yaml", help="Independent upstream R-ANODE settings")
    p.add_argument("--data", help="Prepared dataset path; defaults to data/lhco or data/injection_scan for scans")
    p.add_argument("--results", help="Result directory; defaults to results or results/injection_scan for scans")
    p.add_argument("--fits", type=positive, help="Ensemble fits per RIDDLE/Idealized-RIDDLE/Supervised-RIDDLE/R-ANODE run; does not change LaCathode")
    from riddle.options import add_feature_arguments
    add_feature_arguments(p)
    p.add_argument("--mass-conditioning", action=argparse.BooleanOptionalAction, default=None,
                   help="Condition the RIDDLE residual density on mjj inside the signal region")
    p.add_argument("--background-correction", choices=("none", "bgcorr_40_reguide"), default=None,
                   help="Use the shared 40-epoch corrected latent background denominator and corrected guide")
    p.add_argument("--lacathode-background", choices=("independent", "fixed"), default="independent",
                   help="Retrain each LaCathode background flow (default), or share one flow across classifier fits")
    p.add_argument("--epochs", type=positive, help="Override RIDDLE/Idealized-RIDDLE/Supervised-RIDDLE/R-ANODE fit epochs and LaCathode classifier epochs; background stages are unchanged")
    p.add_argument("--workers", type=positive, default=2)
    p.add_argument("--scan-bg-workers", type=positive,
                   help="Concurrent background preparations across seeds or retrained scan points (up to 5 by default for Stein methods)")
    p.add_argument("--io-workers", type=positive, default=4,
                   help="Filesystem/host I/O concurrency")
    p.add_argument("--verify-workers", type=positive, default=8,
                   help="Maximum checksum threads per process, independent of I/O and training workers")
    p.add_argument("--torch-threads", type=positive, default=2,
                   help="Intra-op CPU threads per training process (default: 2)")
    p.add_argument("--mps", choices=("auto", "on", "off"), default="auto",
                   help="CUDA MPS policy forwarded to the training framework")
    p.add_argument("--score-sidebands-only", action="store_true",
                   help="Backfill frozen sideband scores from completed native results without training")
    rescoring = p.add_mutually_exclusive_group()
    rescoring.add_argument("--backfill-checkpoint-scores", action="store_true")
    p.add_argument("--checkpoint-trends", action="store_true")
    p.add_argument("--last-epoch", type=positive)
    p.add_argument("--extend-witness-to", type=positive)
    p.add_argument("--checkpoint-archive", nargs="+")
    rescoring.add_argument("--rescore", action="store_true",
                           help="Re-score completed RIDDLE/IAD/Supervised models in --results without training")
    rescoring.add_argument("--rescore-from", help="Re-score frozen RIDDLE/IAD/Supervised models without training; matching source/results roots update in place")
    p.add_argument("--rescore-workers", type=positive, default=1,
                   help="Concurrent re-scoring seeds in run mode or strengths within each scan seed; each uses --workers fit processes (default: 1)")
    p.add_argument("--sideband-scoring", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--sideband-reference-events", type=positive, default=65536)
    p.add_argument("--verbose", type=int, choices=(0, 1, 2), default=1,
                   help="Console detail: 1 concise (default), 2 full diagnostics")
    p.add_argument(
        "--gpu", type=str.lower, choices=GPU_TYPES, default="a100",
        help="Request one GPU of this type (case-insensitive; default: a100); namespace access is still required",
    )
    add_resume_options(p, always_resume=True)
    p.add_argument(
        "--region",
        help="Optional Kubernetes region constraint; defaults to the Jupyter node selector when present",
    )
    p.add_argument(
        "--exclude-node", nargs="+", action="extend", metavar="NODE",
        help="Exclude these Kubernetes node names (space-separated)",
    )
    p.add_argument(
        "--image", help="Override the pinned runtime image from config/nrp/jupyter.yaml"
    )
    p.add_argument("--image-pull-secret", action="append", help="Existing namespace secret for a private image")
    p.add_argument("--output", type=Path)
    args = p.parse_args(argv)
    try:
        if args.pin_image is not None:
            pin_image(args.pin_image)
            return
        text = yaml.safe_dump(job(args), sort_keys=False)
        if args.output:
            if args.output.exists():
                raise FileExistsError("Job definition exists; choose a new filename")
            atomic_write(args.output, lambda path: path.write_text(text))
        else:
            sys.stdout.write(text)
    except (ValueError, OSError) as error:
        p.exit(1, f"[ERROR] {error}\n")


if __name__ == "__main__":
    main()
