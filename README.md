# ClawHunt #22861: ML Framework Security Patching (Harbor task)

`ml-framework-checkpoint-patch/` is a Harbor task. The agent audits and hardens the checkpoint loader of a small ML framework, `tensorforge`. The instruction states the threat model and the security properties that must hold, but does not list the flaws.

| Path | Content |
|---|---|
| `instruction.md` | Task given to the agent |
| `environment/` | Dockerfile, the vulnerable `tensorforge` code and its format specification `docs/FORMAT.md` |
| `solution/solve.sh`, `solution/files/` | Reference solution with regression tests |
| `solution/patch.diff` | The same solution as a diff |
| `tests/` | Verifier: `test.sh`, six test modules, and a copy of the original project in `baseline/` |
| `RUBRIC.md` | 100-point rubric for manual review |
| `BLOCKING_CRITERIA.md` | Conditions that fail a submission outright |

`trial/` holds the Claude Sonnet 5.6 trial: script, submission, transcript, verifier output and scores. `PROVENANCE.md` and `LICENSE` cover origin and licensing.

## Verify

```bash
harbor run --path ./ml-framework-checkpoint-patch --agent oracle   # expect reward 1
harbor run --path ./ml-framework-checkpoint-patch --agent nop      # expect reward 0
```
