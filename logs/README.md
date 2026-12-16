# logs

Run logs from the CLI scripts (`logs/<script>_*.log`). Git-ignored except this file, because logs can contain local paths. Secrets are redacted by `src/utils/privacy.RedactingFilter`, and restricted sample-level content is suppressed before it is written.
