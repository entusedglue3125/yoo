---
id: os-linux-desktop-workflow
name: Linux Desktop & Terminal Verification Playbook
version: 1.0.0
category: os
source: bundled
os: [linux]
match:
  keywords: ["file", "folder", "terminal", "setting", "config", "download", "convert", "shell", "command", "bash", "directory", "path", "process", "install"]
priority: 45
---

# Linux Desktop & Terminal Rules (ported from NVIDIA/NOCA)

- **Search home before the whole disk:** Check `~/`, `~/Downloads`, `~/Documents`, and the active workspace before running slow root-wide finds.
- **Inspect state before acting:** Check current running processes, file paths, or active window before mutating state or repeating a timed-out command.
- **Trust exit codes and stdout, not HTTP 200 or launch signals:** Verify blocking commands returned exit code `0` and expected output rather than assuming launch succeeded.
- **Refresh stale UI observations:** Re-observe the screen or accessibility snapshot after any window change, navigation, modal, or stale element error before issuing the next coordinate action.
- **Keep secrets out of commands and URLs:** Never place API keys, tokens, or passwords in shell commands, URLs, query parameters, or shared logs. Ask the user to sign in directly when credentials are required.
- **Save in original format:** When editing or converting documents/media, preserve the requested format and verify the output file exists before finishing.

## Verification
- After changing a setting or config file, read the changed value back to confirm it persisted.
- After creating, moving, or converting a file, verify the output path exists and is non-empty.
- After terminating or launching a process, confirm actual process state matches the goal.
