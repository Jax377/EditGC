# Preparing edits

A run combines an input source, [prompt presets](../configs/generation/prompts)
and one or more providers. Some experiments use a folder of RGB images. Others read
a manifest produced by an adapter. See the [configurations](../configs/README.md)
and [software record](../SETUP_LOG.md) for the corresponding model identifiers.

## Offline example

Put one PNG file in `data/raw/seed_inputs/`, using the default paths.
The [mock provider](../configs/generation/runs/smoke_mock.yaml) creates deterministic
test outputs and a manifest without contacting an editor.

```sh
uv run --locked --extra dev gconbench-generate --config configs/generation/runs/smoke_mock.yaml
uv run --locked --extra dev gconbench-validate runs/smoke_mock/manifest.jsonl --check-exists
uv run --locked --extra dev gconbench-view --run-id smoke_mock
```

The viewer serves the run locally. The mock images only test the data path.
For a real run, inspect the configuration and run the generation command with
`--dry-run` first. Check the planned inputs, prompts, providers and request count.
A live cloud configuration needs [credentials](setup.md) and can incur charges.

## Files

Generated images are stored below `GCONBENCH_DATA_ROOT`. A run writes
`manifest.jsonl` under its directory in `GCONBENCH_RUNS_ROOT`.
Use `--resume` to continue an existing run. Preserve the manifest used for
evaluation together with the scores. Each [pair](schema.md) records its source,
image hashes, license label and provenance.

For a service that crops an input before editing, record the
[frame alignment](editor_alignment.md). A shift or zoom produced by the editor
itself remains part of the measured change.
