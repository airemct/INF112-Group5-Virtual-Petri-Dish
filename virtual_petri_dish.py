
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==============================================================================
# 1. PARAMETER MAPPING & BIOLOGICAL DATABASE (Dictionary)
# ==============================================================================
BACTERIA_DB = {
    "E. coli": {
        "growth_rate": 0.45,       # Hourly proliferation probability/rate
        "spread_rate": 0.25,       # Probability of spreading to adjacent cells
        "carrying_capacity": 100.0 # Max bacterial density per grid cell
    },
    "S. aureus": {
        "growth_rate": 0.35,
        "spread_rate": 0.20,
        "carrying_capacity": 100.0
    },
    "P. aeruginosa": {
        "growth_rate": 0.40,
        "spread_rate": 0.30,
        "carrying_capacity": 100.0
    }
}

ANTIBIOTIC_DB = {
    "Ciprofloxacin": {
        "diffusion_coeff": 0.18,   # Spatial diffusion speed across agar
        "mic_threshold": 1.5,      # Minimum Inhibitory Concentration (arbitrary units)
        "kill_rate": 0.65          # Bacterial death rate when concentration > MIC
    },
    "Ampicillin": {
        "diffusion_coeff": 0.14,
        "mic_threshold": 2.5,
        "kill_rate": 0.50
    },
    "Tetracycline": {
        "diffusion_coeff": 0.12,
        "mic_threshold": 3.0,
        "kill_rate": 0.40
    }
}

DOSAGE_LEVELS = {
    "Low": 25.0,
    "Medium": 60.0,
    "High": 120.0
}


# ==============================================================================
# 2. VIRTUAL DISH INITIALIZATION & SIMULATION ENGINE (NumPy)
# ==============================================================================
def initialize_dishes(grid_size=50, initial_density=15.0, seed=42):
    """Creates 2D NumPy grids for Control and Experimental petri dishes."""
    np.random.seed(seed)
    # Uniformly seeded bacterial lawn with slight biological variation
    base_lawn = np.random.uniform(initial_density * 0.8, initial_density * 1.2, (grid_size, grid_size))
    
    # Apply circular mask to mimic a round petri dish
    y, x = np.ogrid[:grid_size, :grid_size]
    center = grid_size // 2
    radius = grid_size // 2 - 1
    dish_mask = (x - center)**2 + (y - center)**2 <= radius**2
    
    control_grid = np.where(dish_mask, base_lawn, 0.0)
    treated_grid = control_grid.copy()
    antibiotic_grid = np.zeros((grid_size, grid_size), dtype=float)
    
    return control_grid, treated_grid, antibiotic_grid, dish_mask


def diffuse_and_spread(grid, rate, dish_mask):
    """Computes 2D spatial diffusion/spreading using 4-neighbor finite difference (NumPy)."""
    padded = np.pad(grid, pad_width=1, mode='edge')
    neighbors_sum = (
        padded[:-2, 1:-1] +  # North
        padded[2:, 1:-1] +   # South
        padded[1:-1, :-2] +  # West
        padded[1:-1, 2:]     # East
    )
    laplacian = neighbors_sum - 4 * grid
    updated_grid = grid + rate * laplacian
    updated_grid = np.clip(updated_grid, 0.0, None)
    return np.where(dish_mask, updated_grid, 0.0)


def run_simulation(bacterium_name, antibiotic_name, dosage_value, hours=24, grid_size=50):
    """Runs side-by-side Control and Treated simulations over a given timeframe."""
    bact_params = BACTERIA_DB[bacterium_name]
    ab_params = ANTIBIOTIC_DB[antibiotic_name]
    
    control_grid, treated_grid, antibiotic_grid, dish_mask = initialize_dishes(grid_size=grid_size)
    center = grid_size // 2
    
    # Place antibiotic disk at the center of the treated dish (3x3 disk)
    antibiotic_grid[center-1:center+2, center-1:center+2] = dosage_value
    
    records = []
    
    for hour in range(hours + 1):
        control_total = np.sum(control_grid)
        treated_total = np.sum(treated_grid)
        percent_killed = ((control_total - treated_total) / control_total) * 100 if control_total > 0 else 0.0
        
        # Calculate maximum effective diffusion radius (where concentration >= MIC)
        y, x = np.ogrid[:grid_size, :grid_size]
        distances = np.sqrt((x - center)**2 + (y - center)**2)
        active_zone = distances[antibiotic_grid >= ab_params["mic_threshold"]]
        diffusion_radius = float(np.max(active_zone)) if active_zone.size > 0 else 0.0
        
        records.append({
            "Hour": hour,
            "Control_Bacteria": round(control_total, 2),
            "Treated_Bacteria": round(treated_total, 2),
            "Percent_Killed": round(percent_killed, 2),
            "Diffusion_Radius_mm": round(diffusion_radius, 2)
        })
        
        if hour == hours:
            break
            
        # --- Step A: Control Dish Growth & Spatial Spread ---
        c_growth = bact_params["growth_rate"] * control_grid * (1 - control_grid / bact_params["carrying_capacity"])
        control_grid = control_grid + c_growth
        control_grid = diffuse_and_spread(control_grid, bact_params["spread_rate"] * 0.1, dish_mask)
        control_grid = np.clip(control_grid, 0.0, bact_params["carrying_capacity"])
        
        # --- Step B: Antibiotic Radial Diffusion ---
        antibiotic_grid = diffuse_and_spread(antibiotic_grid, ab_params["diffusion_coeff"], dish_mask)
        
        # --- Step C: Treated Dish Growth vs. Antibiotic Killing ---
        t_growth = bact_params["growth_rate"] * treated_grid * (1 - treated_grid / bact_params["carrying_capacity"])
        
        # Concentration-dependent killing where antibiotic exceeds MIC
        effective_conc = np.maximum(0.0, antibiotic_grid - ab_params["mic_threshold"])
        killing_factor = ab_params["kill_rate"] * (effective_conc / (effective_conc + ab_params["mic_threshold"]))
        t_death = killing_factor * treated_grid
        
        treated_grid = treated_grid + t_growth - t_death
        treated_grid = diffuse_and_spread(treated_grid, bact_params["spread_rate"] * 0.1, dish_mask)
        treated_grid = np.clip(treated_grid, 0.0, bact_params["carrying_capacity"])
        
    df_results = pd.DataFrame(records)
    return df_results, control_grid, treated_grid, dish_mask


# ==============================================================================
# 3. TIME-SERIES DATA LOGGING & FILTERING (Pandas)
# ==============================================================================
def analyze_results(df):
    """Calculates hourly population changes and filters critical drop periods."""
    df["Hourly_Change_Treated"] = df["Treated_Bacteria"].diff().fillna(0.0)
    
    # Filter hours where treated population drops rapidly (negative net change) or >50% killed
    rapid_drop_df = df[(df["Hourly_Change_Treated"] < -150) | (df["Percent_Killed"] >= 50.0)]
    return df, rapid_drop_df


# ==============================================================================
# 4. VISUALIZATION DASHBOARD & WHAT-IF COMPARISON (Matplotlib)
# ==============================================================================
def plot_dashboard(bacterium, antibiotic, selected_dose_label, df_main, control_grid, treated_grid, dish_mask):
    """Generates a 4-panel visualization dashboard and saves it as a high-res PNG."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"Virtual Petri Dish Simulation: {bacterium} vs. {antibiotic} ({selected_dose_label} Dose)",
        fontsize=15, fontweight="bold"
    )
    
    # Mask outside of the circular dish as NaN for clean visualization
    c_plot = np.where(dish_mask, control_grid, np.nan)
    t_plot = np.where(dish_mask, treated_grid, np.nan)
    
    # Panel 1: Control Dish Heatmap
    im1 = axes[0, 0].imshow(c_plot, cmap="YlGn", vmin=0, vmax=100)
    axes[0, 0].set_title("Control Dish (No Antibiotic) - 24h")
    axes[0, 0].set_xlabel("X Position (mm)")
    axes[0, 0].set_ylabel("Y Position (mm)")
    plt.colorbar(im1, ax=axes[0, 0], label="Bacterial Density")
    
    # Panel 2: Treated Dish Heatmap (Showing Zone of Inhibition)
    im2 = axes[0, 1].imshow(t_plot, cmap="YlGn", vmin=0, vmax=100)
    axes[0, 1].set_title(f"Experimental Dish ({selected_dose_label} Dose) - 24h")
    axes[0, 1].set_xlabel("X Position (mm)")
    axes[0, 1].set_ylabel("Y Position (mm)")
    plt.colorbar(im2, ax=axes[0, 1], label="Bacterial Density")
    
    # Panel 3: Comparative Growth Curve (Control vs. Treated)
    axes[1, 0].plot(df_main["Hour"], df_main["Control_Bacteria"], label="Control (No Drug)", color="#2ca02c", linewidth=2.5)
    axes[1, 0].plot(df_main["Hour"], df_main["Treated_Bacteria"], label=f"Treated ({selected_dose_label})", color="#d62728", linewidth=2.5, linestyle="--")
    axes[1, 0].set_title("Bacterial Population Dynamics Over Time")
    axes[1, 0].set_xlabel("Time (Hours)")
    axes[1, 0].set_ylabel("Total Viable Bacteria (A.U.)")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()
    
    # Panel 4: "What-If" Dose Comparison (Low vs. Medium vs. High)
    colors = {"Low": "#ff7f0e", "Medium": "#1f77b4", "High": "#9467bd"}
    what_if_summary = []
    
    for label, dose_val in DOSAGE_LEVELS.items():
        df_dose, _, _, _ = run_simulation(bacterium, antibiotic, dose_val)
        axes[1, 1].plot(df_dose["Hour"], df_dose["Treated_Bacteria"], label=f"{label} ({dose_val} µg)", color=colors[label], linewidth=2)
        final_row = df_dose.iloc[-1]
        what_if_summary.append({
            "Dosage_Level": f"{label} ({dose_val} µg)",
            "Final_Bacteria": final_row["Treated_Bacteria"],
            "Percent_Killed (%)": final_row["Percent_Killed"],
            "Max_Inhibition_Radius (mm)": final_row["Diffusion_Radius_mm"]
        })
        
    axes[1, 1].set_title("'What-If' Dosage Comparison")
    axes[1, 1].set_xlabel("Time (Hours)")
    axes[1, 1].set_ylabel("Total Viable Bacteria (A.U.)")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig("simulation_results.png", dpi=300)
    plt.show()
    
    return pd.DataFrame(what_if_summary)


# ==============================================================================
# 5. USER INTERACTION & MAIN EXECUTION
# ==============================================================================
def get_user_choice(prompt_text, options_dict, default_key):
    """Prompts user for input with safe fallback to default option."""
    options_list = list(options_dict.keys())
    print(f"\nAvailable {prompt_text}: {', '.join(options_list)}")
    choice = input(f"Select {prompt_text} (Press Enter for default '{default_key}'): ").strip()
    return choice if choice in options_dict else default_key


if __name__ == "__main__":
    print("=== Virtual Petri Dish: Bacterial Growth & Antibiotic Simulator ===")
    
    selected_bacterium = get_user_choice("Bacterium", BACTERIA_DB, "E. coli")
    selected_antibiotic = get_user_choice("Antibiotic", ANTIBIOTIC_DB, "Ciprofloxacin")
    selected_dose = get_user_choice("Dosage Level", DOSAGE_LEVELS, "Medium")
    
    print(f"\nRunning 24-hour simulation for {selected_bacterium} with {selected_dose} dose of {selected_antibiotic}...")
    
    # Run primary simulation
    df_sim, ctrl_grid, trt_grid, mask = run_simulation(
        selected_bacterium, selected_antibiotic, DOSAGE_LEVELS[selected_dose]
    )
    
    # Analyze and filter time-series data
    df_sim, df_critical = analyze_results(df_sim)
    
    # Save hourly data to CSV for GitHub repository
    df_sim.to_csv("simulation_data.csv", index=False)
    
    # Display tables in console
    print("\n--- Hourly Simulation Data (First 5 & Last 5 Hours) ---")
    print(pd.concat([df_sim.head(5), df_sim.tail(5)]).to_string(index=False))
    
    print("\n--- Critical Drop / >50% Inhibition Hours (Filtered via Pandas) ---")
    if not df_critical.empty:
        print(df_critical[["Hour", "Treated_Bacteria", "Hourly_Change_Treated", "Percent_Killed"]].to_string(index=False))
    else:
        print("Threshold not reached at this dosage.")
        
    # Generate plots and What-If comparison table
    df_what_if = plot_dashboard(selected_bacterium, selected_antibiotic, selected_dose, df_sim, ctrl_grid, trt_grid, mask)
    
    print("\n--- 'What-If' Dosage Comparison Summary Table ---")
    print(df_what_if.to_string(index=False))
    print("\nFiles saved: 'simulation_results.png' and 'simulation_data.csv'")
