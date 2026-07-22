#!/usr/bin/env python3
"""Verify the latest Railway deployment via the GraphQL logs API.

The dashboard URL (*.up.railway.app) is blocked on the local network, so this
is the only local way to confirm a deploy: fetch the newest deployment for the
service, pull its logs, and check the startup echo mentions the expected
strategy version (read from the package's version.py unless --expect given).

Requires RAILWAY_API_TOKEN, RAILWAY_SERVICE_ID, RAILWAY_ENVIRONMENT — read
from the repo-root .env if not already in the environment.

Usage:
  verify_deploy.py                      # check status + version echo
  verify_deploy.py --filter error       # also dump lines matching a substring
  verify_deploy.py --expect "v28"       # override the expected sentinel
  verify_deploy.py --limit 400
"""
import argparse
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
GRAPHQL = "https://backboard.railway.app/graphql/v2"


def load_env() -> None:
    env_file = REPO_ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def gql(token: str, query: str, variables: dict) -> dict:
    req = urllib.request.Request(
        GRAPHQL,
        data=json.dumps({"query": query, "variables": variables}).encode(),
        headers={"Authorization": f"Bearer {token}",
                 "Content-Type": "application/json",
                 "User-Agent": "curl/8.4.0"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        body = json.load(r)
    if body.get("errors"):
        raise RuntimeError(f"GraphQL error: {body['errors']}")
    return body["data"]


def default_expect():
    for pkg in ("hermes_trading", "nse_hermes"):
        vp = REPO_ROOT / pkg / "version.py"
        if vp.exists():
            m = re.search(r'STRATEGY_VERSION\s*=\s*["\'](\w+)["\']', vp.read_text())
            if m:
                # matches the startup echo printed by run.py at boot
                return f"strategy v{m.group(1)} active"
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect", help="substring that must appear in the logs "
                                     "(default: STRATEGY_VERSION from version.py)")
    ap.add_argument("--filter", action="append", default=[],
                    help="extra substring filter(s) to dump matching log lines")
    ap.add_argument("--limit", type=int, default=200)
    args = ap.parse_args()

    load_env()
    token = os.environ.get("RAILWAY_API_TOKEN")
    service = os.environ.get("RAILWAY_SERVICE_ID")
    envid = os.environ.get("RAILWAY_ENVIRONMENT")
    missing = [n for n, v in [("RAILWAY_API_TOKEN", token),
                              ("RAILWAY_SERVICE_ID", service),
                              ("RAILWAY_ENVIRONMENT", envid)] if not v]
    if missing:
        print(f"FAIL: missing {', '.join(missing)} — add them to {REPO_ROOT}/.env "
              "(Railway dashboard -> service settings / account token)")
        return 1

    data = gql(token, """
      query($sid: String!, $eid: String!) {
        deployments(first: 1, input: {serviceId: $sid, environmentId: $eid}) {
          edges { node { id status createdAt } }
        }
      }""", {"sid": service, "eid": envid})
    edges = data["deployments"]["edges"]
    if not edges:
        print("FAIL: no deployments found for this service/environment")
        return 1
    dep = edges[0]["node"]
    print(f"deployment {dep['id']}  status={dep['status']}  created={dep['createdAt']}")
    if dep["status"] not in ("SUCCESS", "DEPLOYING"):
        print(f"FAIL: latest deployment status is {dep['status']}")
        return 1

    def logs(filt):
        d = gql(token, """
          query($id: String!, $limit: Int!, $filter: String!) {
            deploymentLogs(deploymentId: $id, limit: $limit, filter: $filter) {
              timestamp message severity
            }
          }""", {"id": dep["id"], "limit": args.limit, "filter": filt})
        return d["deploymentLogs"]

    expect = args.expect or default_expect()
    ok = True
    if expect:
        hits = logs(expect)
        if hits:
            print(f"OK: found {len(hits)} log line(s) containing '{expect}':")
            for l in hits[-5:]:
                print(f"  {l['timestamp']}  {l['message']}")
        else:
            print(f"FAIL: no log line contains '{expect}' — the running deploy "
                  "may not have the new strategy version (silent-fail class)")
            ok = False
    else:
        print("note: no --expect and no version.py found; skipping version check")

    for filt in args.filter:
        hits = logs(filt)
        print(f"--- {len(hits)} line(s) matching '{filt}':")
        for l in hits[-40:]:
            print(f"  {l['timestamp']}  [{l.get('severity','')}] {l['message']}")

    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        print(f"FAIL: {e}")
        sys.exit(1)
