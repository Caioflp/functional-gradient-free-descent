#!/usr/bin/env bash

set -e

mkdir -p results/fig

heat_loss_curve(){
    uv run src/plot_loss_evolution.py \
        --results_dir \
            results/heat/lr_0.2/precond \
            results/heat/lr_0.2/no_precond \
        --labels \
            "With preconditioning ($\lambda_k = t_k$)" \
            "Without preconditioning ($\lambda_k \equiv 1$)" \
        --include_distance \
        --loss_ylim 0.0001 $((10**3)) \
        --distance_ylim 0.1 $((10**2)) \
        --output results/fig/heat_equation_loss_curve.png
}

heat_estimates_plot_precond(){
    uv run src/plot_heat_equation.py \
        --results_dir results/heat/lr_0.2/precond \
        --iterations 2 8 50 200 \
        --output results/fig/heat_iterations_precond.png
}

heat_estimates_plot_no_precond(){
    uv run src/plot_heat_equation.py \
        --results_dir results/heat/lr_0.2/no_precond \
        --iterations 2 8 50 200 \
        --output results/fig/heat_iterations_no_precond.png
}

poisson_estimates_plot(){
    uv run src/plot_poisson_equation_L_domain.py \
        --results_dir results/poisson_L_domain \
        --iterations 2 10 20 300 \
        --output results/fig/poisson_iterations.png
}

hjb_lqr_estimates_plot(){
    uv run src/plot_hjb_lqr.py \
        --results_dir results/hjb_lqr \
        --iterations 10 100 500 5000 \
        --output results/fig/hjb_lqr.png
}

echo "Plotting loss curve for heat equation..."
heat_loss_curve
echo "Plotting estimates for heat equation with preconditioning..."
heat_estimates_plot_precond
echo "Plotting estimates for heat equation without preconditioning..."
heat_estimates_plot_no_precond
echo "Plotting estimates for Poisson equation..."
poisson_estimates_plot
echo "Plotting estimates for HJB equation..."
hjb_lqr_estimates_plot
