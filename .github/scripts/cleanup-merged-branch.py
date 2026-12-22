"""Check one merged PR's remote source branch. Deletion requires --apply."""

import argparse
import json
import re
import subprocess
from urllib.parse import quote


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def cleanup(number, apply=False):
    origin = output("git", "remote", "get-url", "--push", "--all", "origin")
    match = re.fullmatch(r"(?:https://github\.com/|git@github\.com:)([\w.-]+/[\w.-]+)", origin)
    if not match:
        raise ValueError("Expected one GitHub origin push URL")
    repo = match[1].removesuffix(".git")

    def api(path=""):
        return json.loads(output("gh", "api", "--hostname", "github.com", f"repos/{repo}{path}"))

    info = api()
    pr = api(f"/pulls/{number}")
    head, base = pr["head"], pr["base"]
    if (info["full_name"] != repo or base["repo"]["full_name"] != repo
            or (head["repo"] or {}).get("full_name") != repo or not pr["merged"]):
        return "Keep: expected a merged PR within origin"
    branch, sha = head["ref"], head["sha"]
    if not branch or branch in {"main", info["default_branch"], base["ref"]}:
        return "Keep: missing, main, default or base branch"
    if not re.fullmatch("[0-9a-f]{40}", sha or ""):
        raise ValueError("Missing or invalid merged head SHA")
    ref = f"refs/heads/{branch}"
    output("git", "check-ref-format", ref)

    def tip():
        return output("git", "ls-remote", "--refs", origin, ref)

    if tip() != f"{sha}\t{ref}":
        return "Keep: branch absent or tip changed"
    details = api("/branches/" + quote(branch, safe=""))
    if details.get("protected") is not False or details["commit"]["sha"] != sha:
        return "Keep: protected, unknown protection or changed tip"
    for key, value in (("head", repo.split("/")[0] + ":" + branch), ("base", branch)):
        pulls = api(f"/pulls?state=open&{key}={quote(value, safe='')}&per_page=1")
        if pulls != []:
            return "Keep: possible open PR dependency"
    if not apply:
        return f"Dry run: eligible {repo} {ref} at {sha}"
    # A PR may still open after the reads. The lease protects concurrent pushes.
    result = subprocess.run(["git", "push", f"--force-with-lease={ref}:{sha}", origin, f":{ref}"])
    latest = tip()
    if latest:
        if latest != f"{sha}\t{ref}":
            return "Keep: branch advanced during cleanup"
        result.check_returncode()
        raise RuntimeError("Remote branch still exists")
    return f"Verified absent: {repo} {ref}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("number", type=int, help="merged pull request number")
    parser.add_argument("--apply", action="store_true", help="delete the eligible remote branch")
    args = parser.parse_args()
    if args.number < 1:
        parser.error("Expected a positive PR number")
    print(cleanup(args.number, args.apply))
