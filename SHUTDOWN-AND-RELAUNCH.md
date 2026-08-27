# Shutting down without burning credit, and relaunching in one command

Two things this covers: getting to **zero cost** right now, and making the next launch take
about three minutes instead of forty.

---

## Part 1 — Stop now

### The one rule

**Stopping vLLM does not stop billing. Only terminating the instance does.**

Lambda charges for an on-demand instance from launch until termination — idle, asleep,
SSH disconnected, doesn't matter. There is no pause state. An A100 40GB left running
overnight is roughly $30.

### Do this

```bash
# on your Mac, from experiments/vllm-on-lambda
source .env
bash scripts/teardown.sh
```

`teardown.sh` handles everything that must happen *before* the disk disappears:

1. **Rescues results** — `results/` and the server log are copied back to your Mac.
   Terminating deletes the instance's disk permanently; anything not copied is gone.
2. **Stops vLLM** — kills the tmux session and any stray `vllm serve` process.
3. **Confirms the GPU is idle** — `nvidia-smi` should list no compute processes.
4. **Prints the console checklist** — because it cannot terminate for you.

### Then terminate, and verify

1. Open <https://cloud.lambda.ai/instances>
2. Select the instance → **Terminate** → confirm
3. **Reload the page** and confirm the list is empty

Step 3 is the one people skip. A termination that didn't take looks identical to one that
did until the invoice arrives. Don't close the tab until the row is gone.

### Also check filesystems

<https://cloud.lambda.ai/filesystems> — these bill per GB-month **whether or not an
instance is attached**. If you created one, decide now:

- **Keep it** if you want the 15 GB model cache for next time (see Part 2). A few GB of
  storage is far cheaper than an idle GPU, and cheaper than your time re-downloading.
- **Delete it** otherwise. An orphaned filesystem is a small charge that runs forever.

### If SSH is already dead

If you can't reach the instance, skip straight to the console and terminate. You lose
whatever was in `results/` on the box — annoying, not expensive. The billing clock is what
matters.

### Verify you're at zero

- Instances list: empty
- Filesystems list: empty, or exactly the one you meant to keep
- Billing page shows no active resources

---

## Part 2 — Make the next launch seamless

### The one command

```bash
cd experiments/vllm-on-lambda
bash scripts/bootstrap.sh 129.x.x.x        # the new instance IP
```

That's the whole thing. `bootstrap.sh` runs from your Mac and:

1. Rewrites `LAMBDA=` in `.env` with the new IP — no hand-editing
2. Clears the stale `known_hosts` entry (Lambda recycles IPs, which is what caused your
   `Host key verification failed`) and waits for `sshd` to come up while the instance boots
3. `rsync`s the project across
4. Installs vLLM — **skipped** if `~/vllm-env/bin/vllm` already exists
5. Starts the server and blocks until `/health` returns 200

It's idempotent, so re-running it against a live instance just restarts the server.

Then two more terminals, as before:

```bash
source .env && bash scripts/tunnel.sh              # terminal 2
source .env && bash scripts/smoke_test.sh          # terminal 3
```

### Skip the 15 GB download: a persistent filesystem

The slowest part of a fresh launch is pulling model weights. A Lambda **filesystem** is a
network volume that survives termination — put the HuggingFace cache on it and you download
each model exactly once, ever.

**One-time setup:**

1. <https://cloud.lambda.ai/filesystems> → **Create filesystem**. Name it e.g. `ml-cache`.
   It must be in the **same region** as the instances you launch — this is the constraint
   that bites, since capacity moves around by region.
2. When launching an instance, attach it. It mounts at `/home/ubuntu/ml-cache`.
3. Tell the tooling to use it — add to `.env` on your Mac:

```bash
export REMOTE_HF_HOME=/home/ubuntu/ml-cache/hf
```

`bootstrap.sh` passes that through to `serve.sh` as `HF_HOME`, so weights land on the
volume instead of the ephemeral disk. First launch downloads; every launch after that
starts serving in ~2 minutes.

**Trade-off:** the filesystem bills per GB-month continuously. For a course you're actively
working through, it's clearly worth it. If you're stepping away for months, delete it and
eat the re-download.

### Pin your SSH config

You already have a `lambda` host entry in `~/.ssh/config`. Make it self-maintaining so a
recycled IP never blocks you again:

```
Host lambda
    HostName 129.x.x.x                    # update this per instance
    User ubuntu
    IdentityFile ~/.ssh/lambda_ed25519
    IdentitiesOnly yes
    ServerAliveInterval 60
    StrictHostKeyChecking accept-new      # first connect just works
    UserKnownHostsFile ~/.ssh/known_hosts_lambda   # keeps churn out of your main file
```

With that, `ssh lambda` works after only changing `HostName`.

### What carries over vs. what doesn't

| Survives termination | Gone forever |
|---|---|
| Everything in this repo on your Mac | The instance's disk: `~/vllm-env`, `~/logs`, `~/vllm-on-lambda` |
| `results/` **if** you ran `teardown.sh` | `results/` if you didn't |
| A Lambda filesystem, if attached | The default `~/.cache/huggingface` (15 GB re-download) |
| Your SSH keys and `.env` | The instance IP |

### Known-good settings for your A100 40GB

From your last session, so you don't rediscover them:

```bash
MODEL=Qwen/Qwen2.5-7B-Instruct     # ungated, no HF_TOKEN needed
MAX_LEN=8192                       # fits: 15.58 GiB weights + 18.93 GiB KV cache
GPU_UTIL=0.90
FLASHINFER_SAMPLER=0               # default — the FlashInfer sampler crashed on this driver
```

`serve.sh` already defaults to all of these.

---

## Quick reference

```bash
# leaving
source .env && bash scripts/teardown.sh
#   -> then terminate at https://cloud.lambda.ai/instances and RELOAD to confirm

# coming back
bash scripts/bootstrap.sh <new-ip>
source .env && bash scripts/tunnel.sh        # terminal 2
source .env && bash scripts/smoke_test.sh    # terminal 3
```

**Before you close the laptop:** instances list empty, filesystems list intentional.
