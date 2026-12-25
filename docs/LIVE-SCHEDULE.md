# Schedule Zeus's private rehearsal

The opt-in daily scheduler starts and stops the local show loop while the
machine and dashboard are already running. It does **not** wake a stopped VM,
publish a stream, open a public port, or start OBS. Keep broadcast approval
in your hands. Without any configured windows it exits without doing anything.

## Try it locally

Start the dashboard bound to loopback, **without** `--go-live` or
`--tiktok-user` and without setting `ZEUS_TIKTOK_USERNAME`. To hear the
lesson segments, enable the live program and use the same local timezone
for its topic date and the timer:

```sh
env -u ZEUS_TIKTOK_USERNAME ZEUS_LIVE_PROGRAM=1 ZEUS_SHOW_TIMEZONE=America/Chicago \
  python -m zeus.dashboard_server --host 127.0.0.1 --port 8765
```

In another shell, use windows of your choice. These are examples, not defaults:

```sh
python -m zeus.live_schedule --timezone America/Chicago \
  --window 12:00-12:20 --window 19:00-19:30
```

For an explicit Mars rehearsal any day, add `ZEUS_SHOW_TOPIC=mars` to the
dashboard environment (omit it to keep the date rotation). Educational-mode
chat recognizes a narrow set of direct personal bait and uses a reviewed,
self-directed humorous redirect without querying the model. The reply filter
also rejects known retaliatory phrases and unsupported readiness claims.
Neither a prompt nor these patterns guarantee moderation or factual accuracy:
review output, supervise the first broadcast continuously, and keep a stop
control available. Never disclose keys or put the moderator dashboard online.

Open `http://127.0.0.1:8765/live` privately. The scheduler must already be
running when a window opens. It skips a window missed during downtime, avoids
a double start during a fall-back hour, and does not reopen a show you stop
manually. It only ends sessions that it started, so it leaves pre-existing
manual shows alone. A turn already generating may delay the stop until the
runner can finish that call. In an emergency, stop the dashboard service.
Use separate windows rather than overlapping or overnight ranges.

## Leave the timer running on the VM

Modify the existing `zeus.service` to remove `--go-live` and any configured
TikTok username. If desired, add environment lines for `ZEUS_LIVE_PROGRAM=1`
and `ZEUS_SHOW_TIMEZONE=America/Chicago`. Apply changes only when no show
is running. The old installer starts the dashboard with `--go-live`, so
do not enable the scheduler alongside that unmodified service.

Once you have chosen actual windows, save a service such as this as
`/etc/systemd/system/zeus-schedule.service`. Adapt the username and Python
path to your VM, and replace the example times.

```ini
[Unit]
Description=Zeus private live rehearsal scheduler
After=zeus.service
Requires=zeus.service

[Service]
Type=simple
User=zeus
ExecStart=/var/lib/zeus/venv/bin/python -m zeus.live_schedule --timezone America/Chicago --window 12:00-12:20 --window 19:00-19:30
Restart=on-failure
RestartSec=5
TimeoutStopSec=30
NoNewPrivileges=yes

[Install]
WantedBy=multi-user.target
```

Then run `sudo systemctl daemon-reload` and
`sudo systemctl enable --now zeus-schedule.service`.
Inspect it with `journalctl -u zeus-schedule.service`.
To turn off automatic starts, use
`sudo systemctl disable --now zeus-schedule.service`. A normal shutdown
closes the window the scheduler owns. If the scheduler is forcibly killed or
cannot reach the local dashboard, verify the runner stopped before walking
away. This timer is for the internal host, not unattended public broadcasting.
