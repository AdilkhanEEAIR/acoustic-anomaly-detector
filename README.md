# Edge AI Acoustic Anomaly Detector using Quantized Decision Trees

Project 5, Programming Interface and Microcontrollers - Adilkhan Dzhanteliev, EEAIR24

An Arduino Uno (ATmega328P) listens to a small fan with a MAX9814 microphone.
The chip turns the sound into six integer features and runs a small decision tree.
Green LED = the fan is normal, red LED = the fan has a fault. No computer is needed for the decision.

Research question: can time-domain acoustic features give reliable real-time fault detection
on 8-bit hardware without special accelerators?

## Folders

| Path | What it is |
|---|---|
| `firmware/acoustic_detector/acoustic_detector.ino` | Firmware, registers only: ADC free-running, TIMER2 sampling, TIMER1 timing, TIMER0 PWM, UART |
| `firmware/acoustic_detector/model.h` | Decision tree as C code. `train.py` writes this file |
| `python/logger.py` | Records features from the board into `data/` |
| `python/train.py` | Trains the tree, compares float and integer thresholds, writes `model.h` and `results/` |
| `python/evaluate.py` | Checks the model on the chip: accuracy and timing |
| `python/sim.py` | Python model of the firmware (same integer math), works with a WAV file |
| `web/index.html` | Live dashboard in the browser (Web Serial, Chrome or Edge) |
| `wokwi/` | Wokwi simulation (potentiometer instead of the microphone) |
| `docs/` | Schematic and breadboard picture |

## Wiring

| Part | Pin |
|---|---|
| MAX9814 OUT | A0 |
| MAX9814 VDD, GND | 5V, GND |
| Fan driver L9110 INA, INB | D5, D6 |
| Green LED, red LED (220 Ohm) | D8, D9 |

## How it works

1. The ADC runs in free-running mode. TIMER2 (CTC) gives an interrupt 4000 times per second.
2. The interrupt adds each sample to running sums. Samples are not stored, the chip has only 2 KB of RAM.
3. Every 2048 samples (0.51 s) the chip calculates the features: `rms`, `p2p`, `crest_x100`, `zcr`, `mad`, `diff_rms`.
4. The decision tree from `model.h` gives the class. Two same answers in a row change the LEDs.
5. One CSV line goes to the PC by UART (115200 baud) with the features, the class and the timing.

All math is integer. TIMER1 measures the time of each step in ticks of 0.5 us.
The same tree with float math is also measured, to compare it with the integer one.

## Commands (115200 baud)

`f` fan on/off, `1`-`9` speed 10-90 %, `0` 100 %, `d` detector LEDs on/off, `r` red LED (detector off), `?` print the header.

## Steps

```powershell
pip install -r requirements.txt
cd python

python logger.py --port COM10 --label off --seconds 120
python logger.py --port COM10 --label normal --seconds 180 --fan-on
python logger.py --port COM10 --label imbalance --seconds 180 --fan-on
python logger.py --port COM10 --label rubbing --seconds 180 --fan-on

python train.py
```

Upload the firmware again after `train.py`, because `model.h` has changed. Then check the chip:

```powershell
python evaluate.py --port COM10 --label normal --seconds 60 --fan-on
python evaluate.py --port COM10 --label imbalance --seconds 60 --fan-on
python evaluate.py --summary
```

Only one program can use the COM port. Close Serial Monitor and the dashboard before running the scripts.

## Simulation in Python

```powershell
python sim.py --demo
python sim.py --wav fan.wav
```

`sim.py` repeats the firmware math step by step, so the features are the same numbers as on the chip.
