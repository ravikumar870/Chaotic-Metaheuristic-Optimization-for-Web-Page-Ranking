"""=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-="
                                           DATASET (TRAIN)
=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-="""

"========================================    READ DATA    ==============================================="


import pandas as pd
import numpy as np

file_path1 = "Dataset/train"
data1 = []

with open(file_path1, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i >= 100000:  
            break
        data1.append(line.strip().split("\t"))  # Split by tabs

df_train = pd.DataFrame(data1)


import pandas as pd

file_path2 = "Dataset/test"
data2 = []

with open(file_path2, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i >= 100000:  
            break
        data2.append(line.strip().split("\t"))  # Split by tabs

df_test = pd.DataFrame(data2)


"====================================    DATA PREPROCESSING    ==========================================="


df_combined = pd.concat([df_train, df_test], ignore_index=True)
# Define column names
df_combined.columns = ["Page ID", "Session ID", "Event Type", "Action_Flag", "Frequency of Views", "Duration", "Click Events", 
                       "Scroll Events", "Hover Events", "Form Interactions", "Page Transitions", "Mouse Movements", "Key Press Events",
                       "Link Clicks", "Exit Intent Detection", "Navigation Path"]



df_combined.replace("None", np.nan, inplace=True)
df_combined.fillna(0, inplace=True)


"=======================================    OPTIMIZATION    =============================================="


import pandas as pd
from Optimization import preprocess_data, HC_PPO, fitness_function, rearrange_data

df_loaded = df_combined
df_processed = preprocess_data(df_loaded)

hc_ppo = HC_PPO(pop_size=50, num_pages=len(df_processed), max_iter=50, df_processed=df_processed)
fitness_vals, time_vals, ranked_pages, best_fitness = hc_ppo.optimize() 

df_rearranged = rearrange_data(df_loaded, ranked_pages)
df_rearranged = df_rearranged.drop(df_rearranged.columns[[16, 17, 18]], axis=1)





