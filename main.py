import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
import warnings
import datetime

warnings.filterwarnings('ignore')

# ==========================================
# 1. DATA PIPELINE (CSE Data Engineering)
# ==========================================
def load_and_preprocess():
    try:
        # Load telemetry and production results
        process_sheets = pd.read_excel('_h_batch_process_data.xlsx', sheet_name=None)
        process_df = pd.concat(process_sheets.values(), ignore_index=True)
        production_df = pd.read_excel('_h_batch_production_data.xlsx')
        
        # Aggregate time-series telemetry into batch-level features
        process_agg = process_df.groupby('Batch_ID').agg({
            'Temperature_C': 'mean',
            'Pressure_Bar': 'mean',
            'Humidity_Percent': 'mean',
            'Motor_Speed_RPM': 'mean',
            'Compression_Force_kN': 'mean',
            'Power_Consumption_kW': 'mean', 
            'Vibration_mm_s': 'max'
        }).reset_index()

        # Merge based on Batch ID
        right_key = 'Batch' if 'Batch' in production_df.columns else production_df.columns[0]
        master_df = pd.merge(process_agg, production_df, left_on='Batch_ID', right_on=right_key)
        print(" Pipeline: Data Ingested and Merged Successfully.")
        return master_df
    except Exception as e:
        print(f"Pipeline Error: {e}")
        return None

# ==========================================
# 2. AI MODEL (Digital Twin Architecture)
# ==========================================
def train_model(df):
    features = ['Temperature_C', 'Motor_Speed_RPM', 'Compression_Force_kN', 'Pressure_Bar']
    targets = ['Hardness', 'Power_Consumption_kW'] 
    
    X, y = df[features], df[targets]
    
    # Using Multi-Output Random Forest to preserve feature-target correlation
    model = MultiOutputRegressor(RandomForestRegressor(n_estimators=150, random_state=42))
    model.fit(X, y)
    return model, features

# ==========================================
# 3. CORE EXECUTION LOGIC
# ==========================================
master_data = load_and_preprocess()

if master_data is not None:
    aeco_model, feat_cols = train_model(master_data)
    golden_h_target = master_data['Hardness'].max()
    
    # --- PHASE 1: AUTO-OPTIMIZATION (Prescriptive Mode) ---
    print("\n" + "="*50)
    print("  PHASE 1: AI AUTO-OPTIMIZATION (Finding Gold)")
    print("="*50)
    
    # Search grid for best parameters
    temp_grid = np.linspace(master_data['Temperature_C'].min(), master_data['Temperature_C'].max(), 10)
    speed_grid = np.linspace(master_data['Motor_Speed_RPM'].min(), master_data['Motor_Speed_RPM'].max(), 10)
    
    best_cfg, max_score = None, -1
    
    for t in temp_grid:
        for s in speed_grid:
            test_pt = pd.DataFrame([[t, s, master_data['Compression_Force_kN'].mean(), master_data['Pressure_Bar'].mean()]], 
                                   columns=feat_cols)
            res = aeco_model.predict(test_pt)
            h, e = res[0][0], res[0][1]
            score = h / (e + 1) # Efficiency Ratio
            if score > max_score:
                max_score, best_cfg = score, (t, s, h, e)

    print(f" AI Suggests: Temp {best_cfg[0]:.1f}°C | Speed {best_cfg[1]:.0f} RPM")
    print(f" Predicted Result: Hardness {best_cfg[2]:.2f} | Energy {best_cfg[3]:.2f} kW")

    # --- PHASE 2: INTERACTIVE SIMULATOR (Human-in-the-loop) ---
    print("\n" + "="*50)
    print("  PHASE 2: OPERATOR INTERACTIVE SIMULATOR")
    print("="*50)
    
    try:
        u_temp = float(input(f"Enter Temp ({master_data['Temperature_C'].min():.1f}-{master_data['Temperature_C'].max():.1f}): "))
        u_speed = float(input(f"Enter Speed ({master_data['Motor_Speed_RPM'].min():.0f}-{master_data['Motor_Speed_RPM'].max():.0f}): "))
        u_force = float(input("Enter Compression Force (kN): "))
        u_pressure = float(input("Enter Pressure (Bar): "))

        u_input = pd.DataFrame([[u_temp, u_speed, u_force, u_pressure]], columns=feat_cols)
        u_res = aeco_model.predict(u_input)
        u_h, u_e = u_res[0][0], u_res[0][1]

        # --- SUSTAINABILITY REPORTING LOGIC ---
        CO2_FACTOR = 0.85 
        baseline_energy = master_data['Power_Consumption_kW'].mean()
        savings = (baseline_energy - u_e) * CO2_FACTOR

        print("\n--- SIMULATION VS GOLDEN TARGET ---")
        print(f"Predicted Hardness: {u_h:.2f} (Target: {golden_h_target:.2f})")
        print(f" Carbon Impact: {'Saving' if savings > 0 else 'Excess'} {abs(savings):.2f} kg CO2/batch")

        # --- AUTO-GENERATE TEXT REPORT ---
        report_filename = "AECO_Prototype_Validation.txt"
        with open(report_filename, "w") as f:
            f.write(f"AECO ENGINE PROTOTYPE REPORT - {datetime.date.today()}\n")
            f.write("="*45 + "\n")
            f.write(f"AI GOLDEN CONFIG: Temp {best_cfg[0]:.1f}C, Speed {best_cfg[1]:.0f}RPM\n")
            f.write(f"USER SIMULATION: Hardness {u_h:.2f}, Energy {u_e:.2f}kW\n")
            f.write(f"CARBON SAVINGS: {savings:.2f} kg CO2 per batch\n")
        print(f"\n Technical validation report saved to {report_filename}")

    except ValueError:
        print("❌ Input Error: Please enter numerical values.")

    # ==========================================
    # 4. VISUALIZATION (Presentation Assets)
    # ==========================================
    plt.style.use('ggplot')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Plot 1: Energy as a Diagnostic Sensor
    sns.regplot(data=master_data, x='Vibration_mm_s', y='Power_Consumption_kW', ax=ax1, color='teal', scatter_kws={'alpha':0.5})
    ax1.set_title('Predictive Maintenance: Vibration vs Energy Signature')

    # Plot 2: Pareto Efficiency Curve
    scatter = ax2.scatter(master_data['Power_Consumption_kW'], master_data['Hardness'], 
                         c=master_data['Motor_Speed_RPM'], cmap='viridis', alpha=0.6, edgecolors='white')
    ax2.scatter(best_cfg[3], best_cfg[2], color='gold', marker='*', s=400, label='AI Recommended Gold Signature', edgecolors='black')
    ax2.scatter(u_e, u_h, color='red', marker='X', s=200, label='Your Simulation Point')
    
    ax2.set_title('Optimization Pareto Front: Quality vs Energy')
    ax2.set_xlabel('Energy Usage (kW)')
    ax2.set_ylabel('Hardness (Quality)')
    plt.colorbar(scatter, ax=ax2, label='Motor Speed (RPM)')
    ax2.legend()
    
    plt.tight_layout()
    plt.show()