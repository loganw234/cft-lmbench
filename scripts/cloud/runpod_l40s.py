#!/usr/bin/env python3
"""RunPod Secure Cloud lifecycle helper for cft-lmbench Phase A (48 GB L40S) & Phase B (>=80 GB).

Reads RUNPOD_API_KEY strictly from the environment or a local non-committed `--env-file`
(e.g. `/root/cft-llm-work/.runpod.env`). Never hardcodes secrets and NEVER auto-terminates
a pod on completion: teardown requires explicit `stop` or `terminate` after local SHA-256
verification of pulled evaluation artifacts.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request

RUNPOD_GQL_URL = "https://api.runpod.io/graphql"
DEFAULT_IMAGE = "runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04"
PHASE_A_GPUS = (
    "NVIDIA L40S",
    "NVIDIA RTX 6000 Ada Generation",
    "NVIDIA L40",
    "NVIDIA A40",
)
PHASE_B_GPUS = (
    "NVIDIA RTX PRO 6000 Blackwell Server Edition",
    "NVIDIA A100-SXM4-80GB",
    "NVIDIA H100 NVL",
    "NVIDIA H100 80GB HBM3",
    "NVIDIA H200",
)


def _load_api_key(env_file: Path | None) -> str:
    key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if key:
        return key
    if env_file and env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("export "):
                s = s[len("export ") :].strip()
            if "=" in s:
                k, v = s.split("=", 1)
                if k.strip() == "RUNPOD_API_KEY":
                    return v.strip().strip('"').strip("'")
    raise SystemExit(
        "FATAL: RUNPOD_API_KEY not found in environment or --env-file. "
        "Export RUNPOD_API_KEY or pass --env-file /path/to/.runpod.env."
    )


def _gql(api_key: str, query: str, variables: dict | None = None) -> dict:
    payload = {"query": query}
    if variables is not None:
        payload["variables"] = variables
    req = urllib.request.Request(
        RUNPOD_GQL_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "cft-lmbench-cloud/1.3",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:400]
        raise SystemExit(f"RunPod HTTP {exc.code}: {body}") from exc
    if data.get("errors"):
        raise SystemExit(f"RunPod GraphQL error: {json.dumps(data['errors'], indent=2)}")
    return data["data"]


def cmd_availability(api_key: str, _args: argparse.Namespace) -> int:
    q = """
    query {
      myself { clientBalance currentSpendPerHr }
      gpuTypes {
        id
        displayName
        memoryInGb
        secureCloud
        securePrice
        lowestPrice(input: {gpuCount: 1, secureCloud: true}) {
          stockStatus
          uninterruptablePrice
        }
      }
    }
    """
    data = _gql(api_key, q)
    me = data["myself"]
    print(f"Balance: ${me['clientBalance']:.2f} | Active spend: ${me['currentSpendPerHr']:.2f}/hr\n")
    wanted = set(PHASE_A_GPUS) | set(PHASE_B_GPUS)
    by_id = {g["id"]: g for g in data["gpuTypes"] if g["id"] in wanted}
    for label, group in (("Phase A (48 GB Secure Cloud)", PHASE_A_GPUS), ("Phase B (>=80 GB Secure Cloud)", PHASE_B_GPUS)):
        print(f"== {label} ==")
        for gid in group:
            g = by_id.get(gid)
            if not g:
                continue
            lp = g.get("lowestPrice") or {}
            price = lp.get("uninterruptablePrice") or g.get("securePrice")
            stock = lp.get("stockStatus") or "Unknown"
            p_str = f"${price:.2f}/hr" if price else "n/a"
            print(f"  {gid:46s} | {g['memoryInGb']:3d} GB | {p_str:10s} | stock={stock}")
        print()
    return 0


def cmd_create(api_key: str, args: argparse.Namespace) -> int:
    pub_key = ""
    if args.ssh_pubkey:
        pub_key = Path(args.ssh_pubkey).read_text(encoding="utf-8").strip()
    env_list = [{"key": "CUDA_DEVICE_ORDER", "value": "PCI_BUS_ID"}]
    if pub_key:
        env_list.append({"key": "PUBLIC_KEY", "value": pub_key})

    q = """
    mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) {
        id
        name
        desiredStatus
        costPerHr
        imageName
        machine { gpuDisplayName }
      }
    }
    """
    inp = {
        "cloudType": "SECURE",
        "gpuCount": 1,
        "volumeInGb": args.volume_gb,
        "containerDiskInGb": args.container_disk_gb,
        "minVcpuCount": args.min_vcpu,
        "minMemoryInGb": args.min_ram_gb,
        "gpuTypeId": args.gpu_type,
        "name": args.name,
        "imageName": args.image,
        "ports": "22/tcp",
        "volumeMountPath": "/workspace",
        "startSsh": True,
        "env": env_list,
    }
    if args.datacenter:
        inp["dataCenterId"] = args.datacenter
    data = _gql(api_key, q, {"input": inp})
    pod = data["podFindAndDeployOnDemand"]
    print(json.dumps(pod, indent=2))
    return 0


def cmd_status(api_key: str, args: argparse.Namespace) -> int:
    q = """
    query {
      myself {
        clientBalance
        currentSpendPerHr
        pods {
          id
          name
          desiredStatus
          costPerHr
          uptimeSeconds
          machine { gpuDisplayName }
          runtime {
            uptimeInSeconds
            ports { ip isIpPublic privatePort publicPort type }
          }
        }
      }
    }
    """
    data = _gql(api_key, q)
    me = data["myself"]
    print(f"Balance: ${me['clientBalance']:.2f} | Active spend: ${me['currentSpendPerHr']:.2f}/hr")
    for pod in me["pods"]:
        if args.pod_id and pod["id"] != args.pod_id:
            continue
        ssh = "pending"
        rt = pod.get("runtime") or {}
        for p in rt.get("ports") or []:
            if p.get("privatePort") == 22 and p.get("isIpPublic"):
                ssh = f"ssh -p {p['publicPort']} root@{p['ip']}"
        print(
            f"  {pod['id']} | {pod['name']} | {pod['desiredStatus']} | "
            f"{(pod.get('machine') or {}).get('gpuDisplayName', '?')} | "
            f"${pod.get('costPerHr', 0):.2f}/hr | {ssh}"
        )
    return 0


def cmd_teardown(api_key: str, args: argparse.Namespace, action: str) -> int:
    if action == "stop":
        q = "mutation($input: PodStopInput!) { podStop(input: $input) { id desiredStatus } }"
    else:
        q = "mutation($input: PodTerminateInput!) { podTerminate(input: $input) }"
    data = _gql(api_key, q, {"input": {"podId": args.pod_id}})
    print(json.dumps(data, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="RunPod Secure Cloud manager for cft-lmbench")
    ap.add_argument(
        "--env-file",
        type=Path,
        default=Path("/root/cft-llm-work/.runpod.env"),
        help="Optional .env file containing RUNPOD_API_KEY",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("availability", help="Query Secure Cloud GPU pricing & stock")

    p_cr = sub.add_parser("create", help="Create a Secure Cloud pod (never auto-terminates)")
    p_cr.add_argument("--name", default="cft-lmbench-phase-a-l40s")
    p_cr.add_argument("--gpu-type", default="NVIDIA L40S")
    p_cr.add_argument("--image", default=DEFAULT_IMAGE)
    p_cr.add_argument("--volume-gb", type=int, default=140)
    p_cr.add_argument("--container-disk-gb", type=int, default=50)
    p_cr.add_argument("--min-vcpu", type=int, default=4)
    p_cr.add_argument("--min-ram-gb", type=int, default=24)
    p_cr.add_argument("--datacenter", default=None)
    p_cr.add_argument("--ssh-pubkey", default=None, help="Path to SSH public key (.pub)")

    p_st = sub.add_parser("status", help="List active pods and SSH connection info")
    p_st.add_argument("--pod-id", default=None)

    p_stop = sub.add_parser("stop", help="Stop a running pod")
    p_stop.add_argument("--pod-id", required=True)

    p_term = sub.add_parser("terminate", help="Terminate a pod AFTER local artifact verification")
    p_term.add_argument("--pod-id", required=True)

    args = ap.parse_args(argv)
    api_key = _load_api_key(args.env_file)
    if args.cmd == "availability":
        return cmd_availability(api_key, args)
    if args.cmd == "create":
        return cmd_create(api_key, args)
    if args.cmd == "status":
        return cmd_status(api_key, args)
    if args.cmd in ("stop", "terminate"):
        return cmd_teardown(api_key, args, args.cmd)
    return 2


if __name__ == "__main__":
    sys.exit(main())
