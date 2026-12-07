#!/usr/bin/env python3
"""Reproduce the model, comparison, metrics, coefficients, and diagnostic figures.

Run: python train.py
Only the benchmark imports sklearn; preprocessing, splitting, regression training,
gradients, and evaluation metrics for the two scratch models are our own code.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression

from price_model.linear import gradient_descent, normal_equation, regression_metrics
from price_model.preprocessing import CATEGORIES, INPUT_COLUMNS, Preprocessor, clean_data, split_indices
from price_model.predictor import PricePredictor

ROOT = Path(__file__).resolve().parent
DATASET_URL = "https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho"


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def make_figures(output, y, prediction, coefficients, history, normal_loss):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "figure.facecolor": "white",
                         "axes.labelcolor": "#26364a", "text.color": "#17253b"})
    color, accent = "#5442b0", "#098d83"
    errors = y - prediction
    def save(name, fig):
        fig.tight_layout(pad=1.3)
        fig.savefig(output / f"{name}.png", dpi=175, bbox_inches="tight")
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(y, prediction, s=22, alpha=.55, color=color, edgecolor="none")
    low, high = min(float(y.min()),float(prediction.min())), max(float(y.max()),float(prediction.max()))
    ax.plot([low, high],[low,high], color=accent, lw=1.5, linestyle="--",label="Perfect prediction")
    ax.set(xlabel="Actual listed price (lakh INR)", ylabel="Predicted price (lakh INR)", title="Held-out actual and predicted prices")
    ax.legend(frameon=False);save("actual_vs_predicted",fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(prediction, errors, s=22, alpha=.55, color=color, edgecolor="none");ax.axhline(0, color=accent,ls="--")
    ax.set(xlabel="Predicted price (lakh INR)",ylabel="Residual: actual minus predicted (lakh INR)",title="Held-out residuals reveal model limitations")
    save("residuals_vs_fitted",fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(errors, bins=40, color=color, alpha=.8, edgecolor="white",density=True)
    grid = np.linspace(errors.min(), errors.max(), 300)
    ax.plot(grid,stats.norm.pdf(grid,loc=errors.mean(),scale=errors.std(ddof=1)),color=accent,lw=2,label="Normal curve with same mean and SD")
    ax.set(xlabel="Residual (lakh INR)",ylabel="Density",title="Held-out residual distribution");ax.legend(frameon=False,fontsize=9)
    save("residual_histogram",fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    (theoretical, ordered), (slope,intercept,r)=stats.probplot(errors,dist="norm")
    ax.scatter(theoretical,ordered,s=22,color=color,alpha=.7,edgecolor="none")
    ax.plot(theoretical,intercept+slope*theoretical,color=accent,lw=1.8,label="Normal reference line")
    ax.set(xlabel="Theoretical Normal quantile",ylabel="Ordered residual (lakh INR)",title="Normal Q-Q plot of held-out residuals");ax.legend(frameon=False)
    save("residual_qq",fig)
    fig, axes = plt.subplots(1,2,figsize=(10,4))
    h=pd.DataFrame(history)
    axes[0].plot(h.iteration,h.half_mse,color=color);axes[0].axhline(normal_loss,color=accent,ls="--",label="Normal-equation optimum")
    axes[0].set(xlabel="Gradient descent iteration",ylabel="J = half-MSE (lakh INR squared)",title="Training objective");axes[0].legend(frameon=False,fontsize=8)
    axes[1].semilogy(h.iteration,np.maximum(h.gradient_inf_norm,1e-14),color=color)
    axes[1].set(xlabel="Gradient descent iteration",ylabel="Maximum absolute gradient",title="Convergence check")
    save("learning_curve",fig)
    rows=[r for r in coefficients if r["feature"]!="intercept"]
    labels=[]
    for r in rows:
        if r['feature']=='age_years': labels.append('Age / year')
        elif r['feature']=='distance_10k_km': labels.append('Distance / 10,000 km')
        else: labels.append(r['feature'].replace('seller_type=','Seller: ').replace('transmission=','Transmission: ').replace('owner=','Owner: ').replace('fuel=','Fuel: '))
    values=[r['coefficient_lakh'] for r in rows]
    fig,ax=plt.subplots(figsize=(10,6))
    ax.barh(labels,values,color=[accent if v>=0 else color for v in values]);ax.axvline(0,color="#6d7887",lw=.8);ax.invert_yaxis()
    ax.set(xlabel="Price association (lakh INR per stated unit or vs baseline)",title="Original-scale coefficients")
    save("coefficients",fig)


def run_training(data_path, output_dir, reference_year=2020, seed=42, test_fraction=.2):
    data_path, output_dir = Path(data_path), Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    figures=output_dir/'figures';figures.mkdir(exist_ok=True)
    source = pd.read_csv(data_path)
    clean,audit=clean_data(source,reference_year)
    train_idx,test_idx=split_indices(len(clean),test_fraction,seed)
    training,test=clean.iloc[train_idx].copy(),clean.iloc[test_idx].copy()
    pre=Preprocessor(reference_year).fit(training)
    X_train,X_test=pre.transform(training),pre.transform(test)
    y_train=training.selling_price.to_numpy(float)/100000
    y_test=test.selling_price.to_numpy(float)/100000
    normal=normal_equation(X_train,y_train)
    gd,optimization=gradient_descent(X_train,y_train)
    benchmark=LinearRegression(fit_intercept=False).fit(X_train,y_train)
    theta={"normal_equation":normal,"gradient_descent":gd,"sklearn":benchmark.coef_}
    predictions={name:{"train":X_train@weights,"test":X_test@weights} for name,weights in theta.items()}
    predictions['mean_baseline']={"train":np.full(len(y_train),y_train.mean()),"test":np.full(len(y_test),y_train.mean())}
    model_metrics={name:{"train":regression_metrics(y_train,pred['train']),"test":regression_metrics(y_test,pred['test'])} for name,pred in predictions.items()}
    audit.update({"train_rows":len(training),"test_rows":len(test),"features":INPUT_COLUMNS,"design_columns":X_train.shape[1],"seed":int(seed),"test_fraction":float(test_fraction),"rank":int(np.linalg.matrix_rank(X_train)),"condition_number":float(np.linalg.cond(X_train)),"source_file":data_path.name,"source_sha256":hashlib.sha256(data_path.read_bytes()).hexdigest(),"source_url":DATASET_URL})
    limits=[
        "This is a historical educational dataset, not a current market-price model. The CSV has no observation dates; 2020 is a fixed reference assumption based on its latest model year.",
        "Brand, model variant, engine size, vehicle condition, accident history and location are omitted; coefficients can reflect these missing variables and are not causal effects.",
        "One random 80/20 split measures performance for similar historical listings. It is not a guarantee for another region, year or dataset.",
        "Exact source duplicates are removed, but unobserved repeated listings and other sampling biases may remain.",
        "Rare categories have weak support. The sole Electric listing is excluded, so electric vehicles are unsupported.",
        "Unconstrained linear regression can output negative prices. Raw predictions and metrics are never clipped.",
        "No calibrated prediction intervals are provided because the basic constant-variance Normal-error assumptions do not fit the observed residuals well.",
    ]
    fields=[{"name":"year","label":"Manufacture year","type":"integer","min":1900,"max":reference_year,"default":2015},
            {"name":"km_driven","label":"Distance driven (km)","type":"number","min":0,"max":2000000,"default":50000}]
    field_labels={"fuel":"Fuel type","seller_type":"Seller type","transmission":"Transmission","owner":"Ownership history"}
    fields += [{"name":k,"label":field_labels[k],"type":"select","options":v,"default":v[0]} for k,v in CATEGORIES.items()]
    metadata={"title":"Used Car Price Predictor","reference_year":reference_year,"currency":"INR","unit":"lakh INR","fields":fields,
              "methods":[{"id":"normal_equation","label":"Normal equation"},{"id":"gradient_descent","label":"Gradient descent"}],
              "baselines":pre.state["baselines"],"training_ranges":{key:[float(training[key].min()),float(training[key].max())] for key in ['year','km_driven']},
              "category_training_counts":{key:{level:int((training[key]==level).sum()) for level in values} for key,values in CATEGORIES.items()},
              "dataset":audit,"historical_warning":f"Historical educational estimate using a fixed {reference_year} reference year. This is not a current market valuation.",
              "limitations":limits}
    bundle={"schema_version":1,"metadata":metadata,"preprocessor":pre.state,
            "models":{name:{"standardized_coefficients_lakh":w.tolist(),"original_coefficients_lakh":pre.original_coefficients(w).tolist()} for name,w in theta.items()}}
    predictor=PricePredictor(bundle)
    coefficients=predictor.coefficient_table()
    errors=y_test-predictions['normal_equation']['test']
    shap=stats.shapiro(errors)
    spread=stats.spearmanr(np.abs(errors),predictions['normal_equation']['test'])
    residuals={"definition":"actual minus predicted, held-out test rows","shapiro_wilk":{"statistic":float(shap.statistic),"p_value":float(shap.pvalue)},"skewness":float(stats.skew(errors,bias=False)),"excess_kurtosis":float(stats.kurtosis(errors,bias=False)),"mean_lakh":float(errors.mean()),"std_lakh":float(errors.std(ddof=1)),"negative_test_predictions":int((predictions['normal_equation']['test']<0).sum()),"abs_residual_fitted_spearman":{"statistic":float(spread.statistic),"p_value":float(spread.pvalue)},"normality_conclusion":"The Shapiro-Wilk test rejects Normal residuals at alpha=0.05; the Q-Q plot and tails must be reviewed alongside the p-value." if shap.pvalue<.05 else "The Shapiro-Wilk test does not reject Normal residuals at alpha=0.05; this does not prove Normality."}
    history=optimization.pop('history')
    optimization.update({"max_prediction_difference_lakh":float(np.max(np.abs(predictions['normal_equation']['test']-predictions['gradient_descent']['test']))),"max_sklearn_difference_lakh":float(np.max(np.abs(predictions['normal_equation']['test']-predictions['sklearn']['test']))),"normal_equation_train_gradient_inf_norm":float(np.max(np.abs(X_train.T@(X_train@normal-y_train)/len(y_train))))})
    metrics={"dataset":audit,"metric_units":{"mse":"lakh INR squared","rmse":"lakh INR","mae":"lakh INR","r2":"unitless"},"models":model_metrics,"optimization":optimization,"residuals":residuals,"coefficients":coefficients,"limitations":limits,
             "example":predictor.predict({"year":2015,"km_driven":50000,"fuel":"Petrol","seller_type":"Individual","transmission":"Manual","owner":"First Owner"})}
    save_json(output_dir/'model_bundle.json',bundle)
    save_json(output_dir/'metrics.json',metrics)
    save_json(output_dir/'split_indices.json',{"definition":"Zero-based source data rows, excluding CSV header. Indices retain source identity after cleaning.","seed":seed,"train_source_rows":training.source_row.astype(int).tolist(),"test_source_rows":test.source_row.astype(int).tolist()})
    pd.DataFrame(coefficients).to_csv(output_dir/'coefficients.csv',index=False)
    pd.DataFrame(history).to_csv(output_dir/'training_history.csv',index=False)
    export=test[['source_row',*INPUT_COLUMNS,'selling_price']].copy()
    for name in predictions: export[f'{name}_prediction_inr']=predictions[name]['test']*100000
    export['residual_inr']=errors*100000
    export.to_csv(output_dir/'test_predictions.csv',index=False)
    clean.to_csv(output_dir/'cleaned_data.csv',index=False)
    make_figures(figures,y_test,predictions['normal_equation']['test'],coefficients,history,model_metrics['normal_equation']['train']['mse']/2)
    print(f"Rows: {audit['raw_rows']} raw -> {audit['clean_rows']} clean -> {len(training)} train / {len(test)} test")
    for name,values in model_metrics.items():
        m=values['test'];print(f"{name:18s} test MSE={m['mse']:.6f} lakh² | RMSE={m['rmse']:.6f} lakh | MAE={m['mae']:.6f} lakh | R²={m['r2']:.6f}")
    print(f"GD converged={optimization['converged']} after {optimization['iterations']} updates; max test difference={optimization['max_prediction_difference_lakh']:.3e} lakh")
    print(f"Shapiro-Wilk p={shap.pvalue:.3e}; negative held-out predictions={residuals['negative_test_predictions']}")
    print(f"Outputs saved to {output_dir}")
    return metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'data'/'cardekho.csv')
    parser.add_argument('--output',type=Path,default=ROOT/'results')
    parser.add_argument('--reference-year',type=int,default=2020)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--test-fraction',type=float,default=.2)
    args=parser.parse_args()
    run_training(args.data,args.output,args.reference_year,args.seed,args.test_fraction)

if __name__=='__main__': main()
