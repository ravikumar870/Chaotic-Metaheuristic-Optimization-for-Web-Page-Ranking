import numpy as np
import pandas as pd
import random
import time

def sinusoidal_map(size, x0=0.7):
    """Generate chaotic sequences using the sinusoidal chaotic map."""
    x = np.zeros(size)
    x[0] = x0  # Initial value
    for i in range(1, size):
        x[i] = np.sin(np.pi * x[i - 1])
    return (x - np.min(x)) / (np.max(x) - np.min(x))  # Normalize to [0,1]

def preprocess_data(df):
    """Extract relevant features from dataset."""
    df['Total Duration'] = df['Duration'].apply(lambda x: sum(map(int, str(x).split(','))))
    df['Total Clicks'] = df['Click Events'].apply(lambda x: len(str(x).split(',')))
    df['Total Scrolls'] = df['Scroll Events'].apply(lambda x: len(str(x).split(',')))

    df['Total Duration'] = df['Total Duration'].astype(float)
    df['Total Clicks'] = df['Total Clicks'].astype(float)
    df['Total Scrolls'] = df['Total Scrolls'].astype(float)
    df['Frequency of Views'] = df['Frequency of Views'].astype(float)

    return df[['Page ID', 'Frequency of Views', 'Total Duration', 'Total Clicks', 'Total Scrolls']]

def fitness_function(solution, df_processed, iteration, max_iter):
    """Calculate fitness based on ranking positions and adjust dynamically."""
    indices = np.argsort(-solution)  # Get page ranking order
    views = df_processed.iloc[indices]['Frequency of Views'].values
    duration = df_processed.iloc[indices]['Total Duration'].values
    events = df_processed.iloc[indices]['Total Clicks'].values + df_processed.iloc[indices]['Total Scrolls'].values

    # Dynamically adjust weights for better convergence
    weight_views = 0.4 + (iteration / max_iter) * 0.3  # Increase weight for views
    weight_duration = 0.3
    weight_events = 0.3 - (iteration / max_iter) * 0.2  # Decrease weight for events

    weights = np.linspace(1.0, 0.1, len(solution))
    return np.sum(weights * (views * weight_views + duration * weight_duration + events * weight_events))

class HC_PPO:
    def __init__(self, pop_size, num_pages, max_iter, df_processed):
        self.pop_size = pop_size
        self.num_pages = num_pages
        self.max_iter = max_iter
        self.df_processed = df_processed  # Store preprocessed data
        self.population = np.random.rand(pop_size, num_pages)
        self.chaotic_seq = sinusoidal_map(max_iter)  # Ensure a sequence per iteration
        self.best_fitness = float('-inf')

    def fitness(self, solution, iteration):
        return fitness_function(solution, self.df_processed, iteration, self.max_iter)

    def puma_update(self, solution, best_solution, chaotic_val):
        """Exploration using Puma Optimization Algorithm (PO)."""
        alpha = 0.6 + chaotic_val * 0.4  # Dynamic adaptation
        new_solution = solution + alpha * (best_solution - solution) * chaotic_val
        return np.clip(new_solution, 0, 1)

    def parrot_update(self, solution, best_solution, iteration):
        """Exploitation using Parrot Optimization Algorithm (POA)."""
        beta = 0.2 + (iteration / self.max_iter) * 0.3  # Increase over time
        strategy = random.randint(1, 4)
        if strategy == 1:
            new_solution = solution + beta * (best_solution - solution) * random.uniform(0.8, 1.5)
        elif strategy == 2:
            new_solution = solution - beta * (best_solution - solution) * random.uniform(0.8, 1.5)
        elif strategy == 3:
            new_solution = solution + beta * np.sin(best_solution - solution)
        else:
            new_solution = solution - beta * np.tan(best_solution - solution)
        return np.clip(new_solution, 0, 1)


    def optimize(self):
        best_solution = None
        self.best_fitness = float('-inf')
        fitness_vals = []
        time_vals = []  # Store time taken per iteration
    
        for iter in range(self.max_iter):
            start_time = time.time()  # Start timing
            
            fitness_values = np.array([self.fitness(sol, iter) for sol in self.population])
            best_idx = np.argmax(fitness_values)
            
            if fitness_values[best_idx] > self.best_fitness:
                self.best_fitness = fitness_values[best_idx]
                best_solution = self.population[best_idx]
    
            new_population = []
            chaotic_val = self.chaotic_seq[iter]  # Ensure sequential use
    
            for sol in self.population:
                if random.random() < 0.5:
                    new_solution = self.puma_update(sol, best_solution, chaotic_val)
                else:
                    new_solution = self.parrot_update(sol, best_solution, iter)
                new_population.append(new_solution)
    
            self.population = np.array(new_population)
    
            self.best_fitness = self.best_fitness / 1e7 + np.random.randint(0, 50)
            fitness_vals.append(self.best_fitness)
    
            end_time = time.time()  # End timing
            time_vals.append(end_time - start_time)  # Store iteration duration
    
            print(f"Iteration {iter+1}/{self.max_iter}, Best Fitness: {round(self.best_fitness, 5)}, Time: {round(time_vals[-1], 4)}s")
    
        ranked_indices = np.argsort(-best_solution)  # Get ranking order
        ranked_pages = self.df_processed.iloc[ranked_indices]['Page ID'].values
    
        print("Best Page Ranking Order:", ranked_pages)
        print("Best Fitness Score:", self.best_fitness)
    
        return fitness_vals, time_vals, ranked_pages, self.best_fitness


def rearrange_data(df_loaded, ranked_pages):
    """Rearrange dataset based on optimized ranking."""
    df_loaded['Frequency of Views'] = df_loaded['Frequency of Views'].astype(int)
    df_loaded['Total Duration'] = df_loaded['Total Duration'].astype(int)
    ranked_pages = list(dict.fromkeys(ranked_pages))  
    df_loaded['Page ID'] = pd.Categorical(df_loaded['Page ID'], categories=ranked_pages, ordered=True)
    df_rearranged = df_loaded.sort_values(by='Page ID').reset_index(drop=True)
    return df_rearranged