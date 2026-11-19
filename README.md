# lab-runner

Automation-only repository of the machine account **Kezmozhi**. It runs scheduled jobs of the Microcap Signal Lab
(`Kemo-Stock/microcap-signal-lab-data`) on this account's own GitHub Actions minutes, and writes their results back into
the lab. No code of its own: each job checks out the lab's `live` branch (the tested code) and its `checkpoint1` branch (the
records), runs the same scripts as the lab's own workflow did, and pushes the records to `checkpoint1`.

Research only, not trading advice. US micro and nano caps only.

| Workflow | Replaces (in the lab repo) | Schedule (UTC) |
|---|---|---|
| `lab_daily_intake.yml` | `.github/workflows/daily_intake.yml` | 03:17 Tue–Sat |
| `lab_weekly_inputs.yml` | `.github/workflows/spike_weekly_refresh.yml` | 13:17 Sat |
| `lab_web_hourly.yml` | `.github/workflows/spike_hourly.yml`, only while the lab's copy is paused (bridge, user's OK 18 Nov) | every 10 min, 04:00–20:15 New York (user, 18 Nov) |
| `site_scan.yml` | (none) the dashboard scan, three times a day (user, 19 Nov) | 02:37, 11:47, 18:17 (Tue-Sat / Mon-Fri) |
| `check.yml` | (none) a one-minute access check, run by hand | on demand |

The lab's own copies of the two jobs are disabled once the runner's copies are checked, so each job runs in one place only.

## Secrets (names only; values live in GitHub, never in the repository)

| Name | What |
|---|---|
| `LAB_REPO_TOKEN` | fine-grained token of Kemo-Stock: only `microcap-signal-lab-data`, Contents read and write, Actions read |
| `ALPACA_KEY_ID`, `ALPACA_SECRET` | the lab's Alpaca market-data key |
| `HF_TOKEN` | Hugging Face token with write access to `Kemo2026/microcap-research-archive` |
| `SEC_USER_AGENT` | the contact string the SEC asks for |

GitHub's terms allow one free machine account per person, used only for automated tasks: use this account for these jobs only.
