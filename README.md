# traffic-signal-rl
# Traffic Signal Optimization using Reinforcement Learning (DQN)

## Overview
This project implements a Reinforcement Learning–based traffic signal control system for a 4-way intersection.
A Deep Q-Network (DQN) agent learns to dynamically switch traffic lights to reduce vehicle queue lengths,
especially during rush-hour traffic conditions.

## Problem Statement
Traditional fixed-time traffic signals cannot adapt to changing traffic patterns.
This project aims to optimize traffic flow by learning an adaptive signal control policy.

## Dataset / Environment
- No external dataset is used.
- Traffic is synthetically generated using a custom simulation environment.
- Vehicles arrive randomly at North, South, East, and West lanes.
- Rush-hour traffic is simulated by increasing arrival rates at specific time intervals.

## Methodology
- **State Space:** Queue lengths in all four directions + current signal phase
- **Action Space:** Switch signal (NS Green / EW Green)
- **Reward Function:** Negative sum of queue lengths
- **Algorithm:** Deep Q-Network (DQN)
- **Baseline:** Fixed-time traffic signal controller

## Files Description
- `simulation.py` – Traffic environment simulation
- `agent.py` – DQN agent implementation
- `train.py` – Training loop for the RL agent
- `baseline.py` – Fixed-time signal controller
- `compare_performance.py` – Compares RL vs baseline
- `run_simulation.py` – Runs trained agent
- `comparison_results.png` – Performance comparison graph
- `simulation_results.png` – Queue lengths visualization

## Results
The RL-based controller significantly reduces total queue lengths compared to the fixed-time controller,
especially during rush-hour periods.

## How to Run
```bash
pip install torch matplotlib numpy
python traffic_rl/train.py
python traffic_rl/run_simulation.py
python traffic_rl/compare_performance.py




## Demo Video
YouTube Link: https://youtu.be/NzPY7V5m_tY
