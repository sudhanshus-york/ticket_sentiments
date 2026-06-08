# Sentiment job (every 4 hours)

This runs sentiment analysis automatically **every 4 hours** on the server (or your Mac for local testing).

It does **not** affect the live dashboard. Users can keep using the site while you set this up.

---

## What it does

Every 4 hours the server runs `main.py`, finds tickets that still need sentiment analysis, and saves the results to the database. The dashboard shows those results the next time someone opens it.

**Schedule:** at minute `0` of every 4th hour — **12:00 AM, 4:00 AM, 8:00 AM, 12:00 PM, 4:00 PM, 8:00 PM** (server local clock).

---

## What you need

- The project folder is deployed (same code as production)
- A `.env` file in the project folder (database + OpenAI settings)
- Python virtual environment (`venv`) is installed

Example folder paths:

| Environment | Path |
|-------------|------|
| Production server | `/opt/tickets_sentiments_analysis` |
| Local Mac | `/Users/sudhanshu.s/Documents/ticketing-system/tickets_sentiments_analysis` |

Use your real path if it is different.

---

## Step 1 — Log in (production) or open Terminal (Mac)

**Production:**

```bash
ssh deploy@your-server
cd /opt/tickets_sentiments_analysis
```

**Local Mac:**

```bash
cd /Users/sudhanshu.s/Documents/ticketing-system/tickets_sentiments_analysis
```

---

## Step 2 — Allow the script to run

```bash
chmod +x scripts/run_sentiment_pipeline.sh
```

---

## Step 3 — Test it once by hand

```bash
bash scripts/run_sentiment_pipeline.sh
```

Check the log:

```bash
tail -30 logs/cron_sentiment_pipeline.log
```

You should see lines with `START` and `END`. If you see `ERROR`, fix that before the next step.

---

## Step 4 — Add the every-4-hours schedule

Open the cron list for your user:

```bash
crontab -e
```

**Production** — paste (change path if needed):

```
0 */4 * * * /opt/tickets_sentiments_analysis/scripts/run_sentiment_pipeline.sh
```

**Local Mac** — paste:

```
0 */4 * * * /Users/sudhanshu.s/Documents/ticketing-system/tickets_sentiments_analysis/scripts/run_sentiment_pipeline.sh
```

If you were testing with a 1-minute line (`* * * * *`), **delete or replace it** with the line above.

Save and close the editor.

Confirm it was saved:

```bash
crontab -l
```

You should see the `0 */4 * * *` line.

---

## Step 5 — Check it worked

**Option A — wait for the next 4-hour slot** (e.g. 4:00 PM if it is 2:00 PM), then run:

```bash
tail -50 logs/cron_sentiment_pipeline.log
```

**Option B — run the script again anytime** (safe to test):

```bash
bash scripts/run_sentiment_pipeline.sh
```

---

## Time zone note

The 4-hour window uses the **machine’s local clock** (server or Mac), not your laptop if they differ.

To see the server time zone:

```bash
timedatectl
```

On Mac:

```bash
date
```

---

## Logs

| File | What it shows |
|------|----------------|
| `logs/cron_sentiment_pipeline.log` | Each scheduled run (start / end / errors) |
| `logs/sentiment_pipeline.log` | Detailed processing inside `main.py` |

---

## Common problems

| Problem | What to do |
|---------|------------|
| `Missing .env` | Add `.env` to the project folder |
| `Missing venv` | Run `python3 -m venv venv` then `pip install -r requirements.txt` |
| Job never runs on schedule | Run `crontab -l` and check the path is correct |
| `SKIP` in the log | A run is already in progress; wait and check again |
| Still running every minute | Remove the old `* * * * *` line from `crontab -e` |

---

## You do not need to

- Restart the dashboard
- Restart nginx
- Stop the website

The scheduled job runs in the background on its own.
