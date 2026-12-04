# Auto-approve Low-risk Actions

Use `/permissions` to let codex approve low-rise actions without human in the loop.
Can also manually set it by adding `approvals_reviewer = "auto_review"` to [~/.codex/config.toml](_codex--config.toml).

# Agent Orchestration

20 August 2026, configurate codex so that:
- it uses the advanced models (e.g. GPT-5.6 Sol) with more effort (e.g. ultra or high) for analysing, planning, coding, and assigning works to sub-agents, and
- use cheap models (e.g. GPT-5.6 Luna/Terra) with less effort (e.g. medium or low) for reading, finding and executing well-defined, clear tasks.

# code-mode host

29 Oct 2026,
the Codex plugin in VS Code (ran on a Windows laptop, but connected to a remote Linux server)
encountered a crash when I asked it to read a local file.
I let the codex plugin to diagnose, it reports:
```
Tool: functions.exec
Input: 1 + 1;
Observed: code-mode host closed its stdout

Input: text({ok: true});
Observed: code-mode host exited with signal 11 (SIGSEGV)
```
and points to `The failure is in the functions.exec code-mode host`.

I let codex cli (on the same remote server) to diagnose,
it reproduced the crash and reported that it is a **virtual memory** issue.
An temporary workaround is:
```shell
# locate the pid of vscode codex plugin
ps -u "$(id -un)" -o pid=,args= | rg '[o]penai\.chatgpt-.*/codex app-server'
# set its virtual memory as unlimited
prlimit --pid <VSCODE_CODEX_PID> --as=unlimited:
# verify that it is set
prlimit --pid <VSCODE_CODEX_PID> --as
```
And a durable fix is adding this **at the end** of ~/.bashrc:
- (inspected on the server) *~/.bash_profile* sources *~/.bashrc* sources */etc/bashrc*,
and the system startup scripts load */etc/profile.d/stacksize.sh*.
```shell
# Allow Code Mode to reserve its virtual address space.
ulimit -S -v unlimited
```
To verify, run
```shell
ulimit -S -v
ulimit -H -v
```
Both should print `unlimited`.

Files:

- [AGENTS.md](AGENTS.md): can be global (~/.codex/AGENTS.md) or project-specific (PROJECT_PATH/AGENTS.md)
- [~/.codex/config.toml](_codex--config.toml)
- [~/.codex/agents/luna-worker.toml](_codex--agents--luna-worker.toml)
- [~/.codex/agents/terra-worker.tom](_codex--agents--terra-worker.toml)
