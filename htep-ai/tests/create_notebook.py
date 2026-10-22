"""
Helper script to generate the evaluation_exploration.ipynb notebook.
Run: python tests/create_notebook.py
"""
import json
import os

notebook = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# HTEP Evaluation Exploration Notebook\n",
                "\n",
                "This notebook loads the results from `evaluate_comprehensive.py` and provides:\n",
                "1. **Summary Dashboard** — aggregate metrics\n",
                "2. **Per-Sample Breakdown** — detailed table\n",
                "3. **Visualizations** — CER, WER, P/R/F1, runtime charts\n",
                "4. **Statistical Tests** — Wilcoxon & bootstrap results\n",
                "5. **Error Analysis** — worst-performing samples\n",
                "\n",
                "### Prerequisites\n",
                "```bash\n",
                "python tests/evaluate_comprehensive.py\n",
                "```"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import json\n",
                "import os\n",
                "import pandas as pd\n",
                "import matplotlib.pyplot as plt\n",
                "import seaborn as sns\n",
                "import numpy as np\n",
                "\n",
                "# Style\n",
                "sns.set_theme(style='whitegrid', palette='muted', font_scale=1.1)\n",
                "plt.rcParams['figure.figsize'] = (12, 5)\n",
                "plt.rcParams['figure.dpi'] = 120\n",
                "\n",
                "# Load results\n",
                "results_path = os.path.join(os.path.dirname(os.path.abspath('__file__')),\n",
                "                            'tests', 'evaluation_results.json')\n",
                "if not os.path.exists(results_path):\n",
                "    # Try relative path\n",
                "    results_path = 'evaluation_results.json'\n",
                "\n",
                "with open(results_path, 'r') as f:\n",
                "    results = json.load(f)\n",
                "\n",
                "agg = results['aggregate']\n",
                "per_sample = results['per_sample']\n",
                "stat_tests = results.get('statistical_tests', {})\n",
                "\n",
                "# Build DataFrame\n",
                "df = pd.DataFrame([s for s in per_sample if 'error' not in s])\n",
                "print(f'Loaded {len(df)} samples from evaluation results.')\n",
                "print(f'Evaluation date: {results[\"metadata\"][\"evaluation_date\"]}')"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "---\n",
                "## 1. Summary Dashboard"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Aggregate metrics summary table\n",
                "summary_data = {\n",
                "    'Metric': [\n",
                "        'CER (Overall)', 'CER (Printed)', 'CER (Handwritten)',\n",
                "        'WER (Overall)',\n",
                "        'Entity Precision', 'Entity Recall', 'Entity F1',\n",
                "        'Runtime (mean/sample)'\n",
                "    ],\n",
                "    'Value': [\n",
                "        f\"{agg['cer']['mean']:.4f}\",\n",
                "        f\"{agg['cer']['printed_mean']:.4f}\" if agg['cer']['printed_mean'] is not None else 'N/A',\n",
                "        f\"{agg['cer']['handwritten_mean']:.4f}\" if agg['cer']['handwritten_mean'] is not None else 'N/A',\n",
                "        f\"{agg['wer']['mean']:.4f}\",\n",
                "        f\"{agg['entity_precision']['mean']:.4f}\",\n",
                "        f\"{agg['entity_recall']['mean']:.4f}\",\n",
                "        f\"{agg['entity_f1']['mean']:.4f}\",\n",
                "        f\"{agg['runtime']['mean_s']:.3f}s\"\n",
                "    ],\n",
                "    '± Std Dev': [\n",
                "        f\"± {agg['cer']['stdev']:.4f}\",\n",
                "        f\"± {agg['cer']['printed_stdev']:.4f}\" if agg['cer'].get('printed_stdev') is not None else '',\n",
                "        f\"± {agg['cer']['handwritten_stdev']:.4f}\" if agg['cer'].get('handwritten_stdev') is not None else '',\n",
                "        f\"± {agg['wer']['stdev']:.4f}\",\n",
                "        f\"± {agg['entity_precision']['stdev']:.4f}\",\n",
                "        f\"± {agg['entity_recall']['stdev']:.4f}\",\n",
                "        f\"± {agg['entity_f1']['stdev']:.4f}\",\n",
                "        f\"± {agg['runtime']['stdev_s']:.3f}s\"\n",
                "    ],\n",
                "    'Accuracy %': [\n",
                "        f\"{(1 - agg['cer']['mean']) * 100:.1f}%\",\n",
                "        f\"{(1 - agg['cer']['printed_mean']) * 100:.1f}%\" if agg['cer']['printed_mean'] is not None else '',\n",
                "        f\"{(1 - agg['cer']['handwritten_mean']) * 100:.1f}%\" if agg['cer']['handwritten_mean'] is not None else '',\n",
                "        f\"{(1 - agg['wer']['mean']) * 100:.1f}%\",\n",
                "        '', '', '', ''\n",
                "    ]\n",
                "}\n",
                "summary_df = pd.DataFrame(summary_data)\n",
                "summary_df.style.set_caption('HTEP Evaluation Summary')"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "---\n",
                "## 2. Per-Sample Breakdown"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Show detailed per-sample metrics\n",
                "display_cols = ['image', 'type', 'cer', 'wer', 'precision', 'recall', 'f1',\n",
                "                'total_time_s', 'entity_tp', 'entity_gt_count', 'entity_pred_count']\n",
                "available_cols = [c for c in display_cols if c in df.columns]\n",
                "df_display = df[available_cols].copy()\n",
                "df_display['image'] = df_display['image'].apply(lambda x: os.path.basename(x))\n",
                "df_display"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "---\n",
                "## 3. Visualizations"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# ---- Chart 1: CER by Document Type ----\n",
                "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n",
                "\n",
                "# Bar chart: Mean CER by type\n",
                "cer_by_type = df.groupby('type')['cer'].agg(['mean', 'std']).reset_index()\n",
                "colors = {'printed': '#4C72B0', 'handwritten': '#DD8452'}\n",
                "bar_colors = [colors.get(t, '#55A868') for t in cer_by_type['type']]\n",
                "axes[0].bar(cer_by_type['type'], cer_by_type['mean'], yerr=cer_by_type['std'],\n",
                "            color=bar_colors, capsize=5, edgecolor='white', linewidth=1.5)\n",
                "axes[0].set_title('Mean CER by Document Type', fontweight='bold')\n",
                "axes[0].set_ylabel('Character Error Rate (CER)')\n",
                "axes[0].set_ylim(0, max(cer_by_type['mean'].max() * 1.5, 0.1))\n",
                "for i, row in cer_by_type.iterrows():\n",
                "    axes[0].text(i, row['mean'] + row['std'] + 0.005,\n",
                "                f\"{row['mean']:.3f}\", ha='center', fontweight='bold')\n",
                "\n",
                "# Box plot: CER distribution\n",
                "type_order = sorted(df['type'].unique())\n",
                "palette = [colors.get(t, '#55A868') for t in type_order]\n",
                "sns.boxplot(data=df, x='type', y='cer', order=type_order, palette=palette,\n",
                "            ax=axes[1], width=0.5)\n",
                "sns.stripplot(data=df, x='type', y='cer', order=type_order,\n",
                "              color='black', alpha=0.4, size=4, ax=axes[1])\n",
                "axes[1].set_title('CER Distribution by Type', fontweight='bold')\n",
                "axes[1].set_ylabel('Character Error Rate (CER)')\n",
                "\n",
                "plt.tight_layout()\n",
                "plt.savefig('tests/chart_cer_by_type.png', dpi=150, bbox_inches='tight')\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# ---- Chart 2: Entity-Level Precision / Recall / F1 ----\n",
                "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n",
                "\n",
                "# Aggregate bars\n",
                "metrics_names = ['Precision', 'Recall', 'F1']\n",
                "metrics_vals = [\n",
                "    agg['entity_precision']['mean'],\n",
                "    agg['entity_recall']['mean'],\n",
                "    agg['entity_f1']['mean']\n",
                "]\n",
                "metrics_std = [\n",
                "    agg['entity_precision']['stdev'],\n",
                "    agg['entity_recall']['stdev'],\n",
                "    agg['entity_f1']['stdev']\n",
                "]\n",
                "bar_colors = ['#4C72B0', '#55A868', '#C44E52']\n",
                "bars = axes[0].bar(metrics_names, metrics_vals, yerr=metrics_std,\n",
                "                   color=bar_colors, capsize=5, edgecolor='white', linewidth=1.5)\n",
                "axes[0].set_title('Entity Extraction: P / R / F1', fontweight='bold')\n",
                "axes[0].set_ylabel('Score')\n",
                "axes[0].set_ylim(0, 1.15)\n",
                "axes[0].axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Baseline (0.5)')\n",
                "axes[0].legend()\n",
                "for bar, val in zip(bars, metrics_vals):\n",
                "    axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.03,\n",
                "                f'{val:.3f}', ha='center', fontweight='bold')\n",
                "\n",
                "# Per-sample grouped bar\n",
                "if len(df) > 0:\n",
                "    df_melted = df[['image', 'precision', 'recall', 'f1']].copy()\n",
                "    df_melted['image'] = df_melted['image'].apply(lambda x: os.path.basename(x).replace('.png','').replace('.jpeg',''))\n",
                "    df_melted = df_melted.melt(id_vars='image', var_name='Metric', value_name='Score')\n",
                "    # Show only first 12 samples to avoid clutter\n",
                "    sample_names = df_melted['image'].unique()[:12]\n",
                "    df_subset = df_melted[df_melted['image'].isin(sample_names)]\n",
                "    sns.barplot(data=df_subset, x='image', y='Score', hue='Metric',\n",
                "                palette={'precision': '#4C72B0', 'recall': '#55A868', 'f1': '#C44E52'},\n",
                "                ax=axes[1])\n",
                "    axes[1].set_title('Per-Sample P/R/F1 (first 12)', fontweight='bold')\n",
                "    axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=45, ha='right')\n",
                "    axes[1].set_ylim(0, 1.1)\n",
                "    axes[1].legend(loc='upper right')\n",
                "\n",
                "plt.tight_layout()\n",
                "plt.savefig('tests/chart_entity_prf.png', dpi=150, bbox_inches='tight')\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# ---- Chart 3: Runtime Distribution ----\n",
                "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n",
                "\n",
                "# Box plot\n",
                "sns.boxplot(data=df, y='total_time_s', ax=axes[0], color='#4C72B0', width=0.4)\n",
                "sns.stripplot(data=df, y='total_time_s', ax=axes[0], color='black', alpha=0.4, size=5)\n",
                "axes[0].set_title('Runtime Distribution (per sample)', fontweight='bold')\n",
                "axes[0].set_ylabel('Time (seconds)')\n",
                "\n",
                "# Bar chart by sample\n",
                "df_sorted = df.sort_values('total_time_s', ascending=False).head(15)\n",
                "bar_colors = ['#DD8452' if t == 'handwritten' else '#4C72B0' for t in df_sorted['type']]\n",
                "axes[1].barh(\n",
                "    df_sorted['image'].apply(lambda x: os.path.basename(x)),\n",
                "    df_sorted['total_time_s'],\n",
                "    color=bar_colors, edgecolor='white'\n",
                ")\n",
                "axes[1].set_title('Slowest Samples (Top 15)', fontweight='bold')\n",
                "axes[1].set_xlabel('Time (seconds)')\n",
                "axes[1].invert_yaxis()\n",
                "\n",
                "plt.tight_layout()\n",
                "plt.savefig('tests/chart_runtime.png', dpi=150, bbox_inches='tight')\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# ---- Chart 4: CER vs Entity F1 Scatter ----\n",
                "fig, ax = plt.subplots(figsize=(8, 6))\n",
                "\n",
                "colors_map = {'printed': '#4C72B0', 'handwritten': '#DD8452'}\n",
                "for doc_type, group in df.groupby('type'):\n",
                "    ax.scatter(group['cer'], group['f1'], label=doc_type,\n",
                "              color=colors_map.get(doc_type, '#55A868'), s=70, alpha=0.7, edgecolors='white')\n",
                "\n",
                "ax.set_xlabel('Character Error Rate (CER)', fontweight='bold')\n",
                "ax.set_ylabel('Entity F1 Score', fontweight='bold')\n",
                "ax.set_title('CER vs Entity F1 — Correlation Analysis', fontweight='bold')\n",
                "ax.legend(title='Type')\n",
                "\n",
                "# Trend line\n",
                "if len(df) >= 3:\n",
                "    z = np.polyfit(df['cer'], df['f1'], 1)\n",
                "    p = np.poly1d(z)\n",
                "    x_line = np.linspace(df['cer'].min(), df['cer'].max(), 100)\n",
                "    ax.plot(x_line, p(x_line), '--', color='gray', alpha=0.6, label=f'Trend (slope={z[0]:.2f})')\n",
                "    ax.legend(title='Type')\n",
                "\n",
                "    # Correlation coefficient\n",
                "    corr = df['cer'].corr(df['f1'])\n",
                "    ax.text(0.05, 0.05, f'Pearson r = {corr:.3f}', transform=ax.transAxes,\n",
                "            fontsize=11, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))\n",
                "\n",
                "plt.tight_layout()\n",
                "plt.savefig('tests/chart_cer_vs_f1.png', dpi=150, bbox_inches='tight')\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "---\n",
                "## 4. Statistical Significance Tests"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Print statistical test results\n",
                "for name, test in stat_tests.items():\n",
                "    print(f\"\\n{'='*60}\")\n",
                "    desc = test.get('description', name)\n",
                "    print(f\"  {desc}\")\n",
                "    print(f\"{'='*60}\")\n",
                "    \n",
                "    if 'p_value' in test and test['p_value'] is not None:\n",
                "        sig = '✅ YES' if test['p_value'] < 0.05 else '❌ NO'\n",
                "        print(f\"  p-value:          {test['p_value']:.6f}\")\n",
                "        print(f\"  Significant:      {sig} (α = 0.05)\")\n",
                "    \n",
                "    if 'observed_diff' in test:\n",
                "        ci_lo = test.get('ci_lower', '?')\n",
                "        ci_hi = test.get('ci_upper', '?')\n",
                "        conf = test.get('confidence', 0.95)\n",
                "        print(f\"  Observed diff:    {test['observed_diff']:.4f}\")\n",
                "        if isinstance(ci_lo, (int, float)):\n",
                "            print(f\"  {int(conf*100)}% CI:          [{ci_lo:.4f}, {ci_hi:.4f}]\")\n",
                "    \n",
                "    if 'statistic' in test and test['statistic'] is not None:\n",
                "        print(f\"  Wilcoxon W-stat:  {test['statistic']:.2f}\")\n",
                "    \n",
                "    if 'baseline' in test:\n",
                "        print(f\"  Baseline:         {test['baseline']}\")\n",
                "    \n",
                "    if 'note' in test:\n",
                "        print(f\"  Note:             {test['note']}\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "---\n",
                "## 5. Error Analysis"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Worst CER samples\n",
                "print('\\n' + '='*60)\n",
                "print('  TOP 5 WORST CER SAMPLES')\n",
                "print('='*60)\n",
                "worst_cer = df.nlargest(5, 'cer')[['image', 'type', 'cer', 'wer', 'f1', 'total_time_s']].copy()\n",
                "worst_cer['image'] = worst_cer['image'].apply(lambda x: os.path.basename(x))\n",
                "display(worst_cer)\n",
                "\n",
                "print('\\n' + '='*60)\n",
                "print('  TOP 5 WORST F1 SAMPLES')\n",
                "print('='*60)\n",
                "worst_f1 = df.nsmallest(5, 'f1')[['image', 'type', 'cer', 'wer', 'precision', 'recall', 'f1']].copy()\n",
                "worst_f1['image'] = worst_f1['image'].apply(lambda x: os.path.basename(x))\n",
                "display(worst_f1)"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Show missing fields for worst-performing samples\n",
                "print('\\n' + '='*60)\n",
                "print('  MISSING FIELDS IN WORST F1 SAMPLES')\n",
                "print('='*60)\n",
                "\n",
                "worst_samples = df.nsmallest(3, 'f1')\n",
                "for _, row in worst_samples.iterrows():\n",
                "    # Find the matching per_sample entry\n",
                "    for s in per_sample:\n",
                "        if s.get('image') == row['image']:\n",
                "            missing = s.get('gt_fields_missing', [])\n",
                "            extra = s.get('pred_fields_extra', [])\n",
                "            print(f\"\\n  {os.path.basename(row['image'])} (F1={row['f1']:.3f}):\")\n",
                "            if missing:\n",
                "                print(f\"    Missing from prediction ({len(missing)}):\")\n",
                "                for m in missing[:10]:\n",
                "                    print(f\"      - {m}\")\n",
                "            if extra:\n",
                "                print(f\"    Extra in prediction ({len(extra)}):\")\n",
                "                for e in extra[:10]:\n",
                "                    print(f\"      + {e}\")\n",
                "            break"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "---\n",
                "## Summary\n",
                "\n",
                "This notebook provides a comprehensive view of the HTEP pipeline's performance.\n",
                "Key takeaways:\n",
                "- **CER/WER** measure raw OCR accuracy at character and word level\n",
                "- **Precision/Recall/F1** measure how well entities are extracted from the OCR output\n",
                "- **Runtime** tracks performance per sample\n",
                "- **Statistical tests** determine if differences between printed/handwritten are significant\n",
                "\n",
                "Re-run `evaluate_comprehensive.py` after changes to update the results."
            ]
        }
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.11.0"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

# Write the notebook
output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "evaluation_exploration.ipynb")
with open(output_path, 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=1)

print(f"Notebook created: {output_path}")
