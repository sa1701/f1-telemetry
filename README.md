# F1 qualifying telemetry comparison

Compare two recorded qualifying laps by estimated lap progress. In 2024 Bahrain Q3, Max Verstappen's lap 16 finished **0.228 s** ahead of Charles Leclerc's lap 18. Leclerc gained an estimated **0.059 s** from 45% to 50% of the lap. [Read the analysis](results/9468-ver16-lec18/analysis.md)

![Bahrain Q3 lap comparison showing the time gap, speed and brake traces](results/9468-ver16-lec18/comparison.png)

## Run it

From the repository root, create and activate a virtual environment. The tool was verified with Python 3.13.7.

```powershell
python -m venv .venv
. ./.venv/Scripts/Activate.ps1
python -m pip install -r requirements.txt pytest
python -m pytest -q
python -m f1_telemetry
```

On macOS or Linux, activate with `source .venv/bin/activate`. The first run fetches historical data from OpenF1. Repeat runs reuse JSON responses in the local `.cache` directory.

| Output | Bahrain Q3 example |
| --- | --- |
| Chart | [comparison.png](results/9468-ver16-lec18/comparison.png) |
| Aligned data | Generate `results/9468-ver16-lec18/aligned.csv` locally with the command above |
| Write-up | [analysis.md](results/9468-ver16-lec18/analysis.md) |

Pass an OpenF1 session key, two three-letter driver codes and their lap numbers to select another pair. Verify the official segment yourself before describing a custom pair as Q1, Q2 or Q3. The API records here identify qualifying and lap numbers. The Bahrain example was checked against the published Q3 results. [OpenF1 API](https://openf1.org/docs/) · [Official Bahrain qualifying results](https://www.formula1.com/en/results/2024/races/1229/bahrain/qualifying)

```powershell
python -m f1_telemetry --session-key 9468 --reference VER --reference-lap 16 --comparison LEC --comparison-lap 18 --max-gap 0.6 --output results/bahrain-gap-06
```

The output folder defaults to a name based on the session and selected laps. Use a distinct output directory when rerunning the same pair with another gap limit so you retain both comparisons.

## 2026 Abu Dhabi qualifying

Isack Hadjar's lap 11 finished **0.117 s** ahead of Kimi Antonelli's lap 19 in Q3. Antonelli was an estimated 0.26 s ahead at about 83% of the lap. The delta then moved 0.198 s towards Hadjar between 85% and 90%. That section has missing samples, so treat its size as less reliable. The chart shades only the largest swings in sections with full data and does not mark this one. [Read the analysis](results/11432-had11-ant19/analysis.md)

![Abu Dhabi Q3 lap comparison showing the time gap, speed and brake traces](results/11432-had11-ant19/comparison.png)

```powershell
python -m f1_telemetry --session-key 11432 --reference HAD --reference-lap 11 --comparison ANT --comparison-lap 19
```

Both lap times match the [official Abu Dhabi qualifying results](https://www.formula1.com/en/results/2026/races/1302/abudhabil/qualifying).

## How to read the result

1. Each trace uses a speed-integrated distance estimate. The tool lines up the same percentage of each driver's lap on a 501-point grid.
2. Delta equals comparison elapsed time minus reference elapsed time. A rising line means the comparison driver is losing time in that interval. A falling line means the driver is gaining time.
3. The chart leaves gaps where the inputs are too far apart to infer a reliable value. The default alignment gap is 0.8 seconds. A separate fixed 0.8-second limit governs samples bracketing each lap timing edge.
4. The finish matches the recorded timing by construction. The report also shows the raw telemetry spans. Because lap start timestamps are approximate and racing lines differ, read the local changes as estimates by lap progress. The brake channel is on or off. The data does not measure pressure or establish why a driver gained time.

To check sensitivity to missing samples, rerun with a 0.6-second gap limit and compare the largest covered gain and loss windows.
