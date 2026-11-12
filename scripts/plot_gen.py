import argparse, logging, math, os, sys, time, yaml, torch, re
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from modules.utils.general import load_pkl




def log_phase(name: str):
    print(f"\n[{name.upper()}] " + "—" * (60 - len(name)))


if __name__ == "__main__":

    # parser = argparse.ArgumentParser()
    # parser.add_argument('-mgs', '--margins', type=str, required=True, help='Path to experiment margins pkl')
    # args = parser.parse_args()

    margins_path = "margins/IBMsim__compute_uncompute__post_q3p__t_cur_lay2_n1_p1_s1__v_mlp_lay2__1029_1804_740.pkl"



    d_macros = []
    spearmans = []
    accs = []


    exp = load_pkl(margins_path)
    if exp['discard']:
        base_path = "margins/simulation__q3d__t_cur_lay2_n1_p1_s1__v_mlp_lay2__1020_1730.pkl"
    else:
        base_path = "margins/simulation__q3p__t_cur_lay2_n1_p1_s1__v_mlp_lay2__1020_1836.pkl"

    base = load_pkl(base_path)


    
    margins_paths = ["margins/IBMsim__compute_uncompute__post_q3p__t_cur_lay2_n1_p1_s1__v_mlp_lay2__1029_1804_740.pkl"]

    d_macros = []
    spearmans = []
    accs = []

    for margins in margins_paths:
        exp = load_pkl(margins)
        if exp['discard']:
            base_path = "margins/simulation__q3d__t_cur_lay2_n1_p1_s1__v_mlp_lay2__1020_1730.pkl"
        else:
            base_path = "margins/simulation__q3p__t_cur_lay2_n1_p1_s1__v_mlp_lay2__1020_1836.pkl"

        base = load_pkl(base_path)
        

        margins_array = []

        for i in range(len(exp["pos_score"])):
            pos_info = {
                "baseline" : base["pos_score"][i],
                "exp" : exp["pos_score"][i],
                "2q_gates" : exp["2q_gates"][i],
                "correct": "Similar"
                }
            margins_array.append(pos_info)
            neg_info = {
                "baseline" : base["neg_score"][i],
                "exp" : exp["neg_score"][i],
                "2q_gates" : exp["2q_gates"][i],
                "correct": "Dissimilar"
                }
            margins_array.append(neg_info)

        df = pd.DataFrame(margins_array)
        spearman_corr, p_value = spearmanr(df['baseline'], df["exp"])





    

    # df = pd.DataFrame(exp)
    # df["correct"] = np.where(df["margin"] > 0, "Correct", "Incorrect")
    # # spearman_corr, p_value = spearmanr(df['baseline'], df["exp"])

    print(df.head(10))

    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    import numpy as np


    # Set style
    sns.set_context("paper", font_scale=1.5)
    sns.set_style("whitegrid")
    sns.set_palette("Set1")  # Color palette for categories

    # Create figure
    plt.figure(figsize=(10, 8))
    run_type = "2q_gates"



    # Scatter plot with hue for categories
    sns.scatterplot(data=df, x=run_type, y="exp", 
                    hue="correct",
                    edgecolor='black',
                    s=80, alpha=0.8)

    # # Add diagonal reference line
    # min_val = min(df['baseline'].min(), df[run_type].min())
    # max_val = max(df['baseline'].max(), df[run_type].max())
    plt.axhline(0, color="black", linewidth=0.8)


    # Labels and title
    plt.ylabel('Margins')
    plt.xlabel(f'{"Qubits count" if run_type == "num_qubits" else "Two-qubit gates"}')
    plt.title(f'{"Qubits count" if run_type == "num_qubits" else "Two-qubit gates"} vs fidelity margins ')

    # plt.text(0.05, 0.85, f'Spearman ρ = {spearman_corr:.4f}',
    #          transform=plt.gca().transAxes,
    #          verticalalignment='top',
    #          )

    # Customize legend
    plt.legend(title="Classification", loc='right')

    plt.tight_layout()
    # plt.show()
    plt.savefig(f"images/plots/{exp.get('provider', "simulation")}_{exp['measurement_method']}_{'disc' if exp['discard'] else 'post'}.png")

    # base_margins = np.array(base["margin"])
    # exp_margins = np.array(exp["margin"])


    # print("acc:")
    # print(np.sum(exp_margins > 0)/len(exp_margins))
    # accs.append(np.sum(exp_margins > 0)/len(exp_margins))

    # print("mean:")
    # print(np.mean(exp_margins))


    # print(f"Dmacro: {np.mean(np.abs(base_margins - exp_margins))}")
    # d_macros.append(np.mean(np.abs(base_margins - exp_margins)))
    # print(f"Spearman: {spearman_corr}")
    # spearmans.append(spearman_corr)

# print("hey")
# print(d_macros)
# # d_macros = np.array(d_macros)
# # spearmans = np.array(spearmans)
# print("hey")

# print("Benchmark Emulation Results")
# print(f" {'Metric Key':<35} | {'Value / Score':<25}")
# print(" " + "—" * 63)
# print(f"  {'Accuracy (Mean ± Std)':<34} | \033[92m{np.mean(accs):.4f} ± {np.std(accs):.4f}\033[0m")
# print(f"  {'Spearman (Mean ± Std)':<34} | \033[92m{np.mean(spearmans):.4f} ± {np.std(spearmans):.4f}\033[0m")
# print(f"  {'D_macro (Mean ± Std)':<34} | \033[92m{np.mean(d_macros):.4f} ± {np.std(d_macros):.4f}\033[0m")
# print(" " + "—" * 63 + "\n")