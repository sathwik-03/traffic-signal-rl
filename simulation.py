import numpy as np

class TrafficIntersectionEnv:
    def __init__(self):
        # 4 lanes: North, East, South, West
        # State: [queue_N, queue_E, queue_S, queue_W, current_phase]
        # Actions: 0 = NS Green, 1 = EW Green
        self.num_lanes = 4
        self.queues = np.zeros(self.num_lanes)
        self.current_phase = 0 # 0: NS, 1: EW
        self.max_queue = 20
        self.time_step = 0
        self.max_steps = 1000
        
        # Traffic generation rates (cars per step)
        self.base_arrival_rates = [0.05, 0.05, 0.05, 0.05] 
        self.arrival_rates = self.base_arrival_rates[:]
        self.flow_rate = 0.5 # Cars passing when green

    def reset(self):
        self.queues = np.zeros(self.num_lanes)
        self.current_phase = 0
        self.time_step = 0
        return self._get_state()

    def _get_state(self):
        # Normalize queues for better NN performance
        state = np.append(self.queues / self.max_queue, [self.current_phase])
        return state

    def step(self, action):
        self.time_step += 1
        
        # Switch phase if requested
        if action != self.current_phase:
            self.current_phase = action
            # modeled yellow light delay or switching penalty could be added here
        
        # Update arrival rates for Rush Hour (e.g., steps 200-400 and 600-800)
        if (200 <= self.time_step <= 400) or (600 <= self.time_step <= 800):
            # Rush hour: Increase traffic significantly
            self.arrival_rates = [x * 4 for x in self.base_arrival_rates]
        else:
            self.arrival_rates = self.base_arrival_rates[:]

        # Generate traffic
        for i in range(self.num_lanes):
            if np.random.rand() < self.arrival_rates[i]:
                self.queues[i] += 1
        
        # Clear traffic based on phase
        # Phase 0: NS Green (Indices 0, 2)
        # Phase 1: EW Green (Indices 1, 3)
        active_lanes = [0, 2] if self.current_phase == 0 else [1, 3]
        
        passed_cars = 0
        for i in active_lanes:
            if self.queues[i] > 0:
                # Flow rate check (probabilistic flow)
                if np.random.rand() < self.flow_rate:
                    self.queues[i] -= 1
                    passed_cars += 1
        
        # Cap queues
        self.queues = np.clip(self.queues, 0, self.max_queue)
        
        # Calculate Reward: Negative total queue length
        reward = -np.sum(self.queues)
        
        # Done condition
        done = self.time_step >= self.max_steps
        
        return self._get_state(), reward, done, {}

    def render(self):
        phase_str = "NS Green" if self.current_phase == 0 else "EW Green"
        print(f"Step: {self.time_step} | Phase: {phase_str}")
        print(f"Queues: N:{self.queues[0]:.0f} E:{self.queues[1]:.0f} S:{self.queues[2]:.0f} W:{self.queues[3]:.0f}")
        print("-" * 30)
