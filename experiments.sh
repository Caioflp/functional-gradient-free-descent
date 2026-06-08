#!/usr/bin/env bash

set -e

hjb_lqr() {
    uv run python src/hjb_lqr.py \
            --results_dir results/hjb_lqr \
            --T 1 \
            --x_bar 5 \
            --space_dim 5 \
            --K_mean 1024 \
            --sample_size_domain $((8*1024)) \
            --sample_size_end $((1*1024)) \
            --precision 0.05 \
            --lr 0.02 \
            --prebasis_scaling_factor 20 \
            --plot_period 100 \
            --plot_x_bar 3 \
            --loss_callback_period 10 \
            --iterate_callback_period 1 \
            --n_epochs 5001 \
            --rescale_eq \
            --hardcoded_end
}

poisson_L_domain() {
    uv run src/poisson_equation_L_domain.py \
        --results_dir results/poisson_L_domain \
        --iterate_callback_period 1 \
        --plot_period 1000 \
        --K_mean 128 \
        --sample_size_divisor 4 \
        --sample_size_domain $(python -c "print(16 * 1024)") \
        --sample_size_boundary $(python -c "print(4 * 1024)") \
        --prebasis_scaling_factor 2.0 \
        --precision 0.1 \
        --n_epochs 300 \
        --lr 0.1
}

heat_equation(){
    lr=0.2

    uv run src/heat_equation_on_a_bar.py \
        --results_dir results/heat/lr_$lr/no_precond \
        --iterate_callback_period 1 \
        --plot_period 1000 \
        --K_mean 64 \
        --sample_size_divisor 2 \
        --sample_size_interior $(python -c "print(16 * 1024)") \
        --sample_size_start $(python -c "print(4 * 1024)") \
        --sample_size_boundary $(python -c "print(4 * 1024)") \
        --prebasis_scaling_factor 2.0 \
        --precision 0.1 \
        --n_epochs 300 \
        --lr $lr

    uv run src/heat_equation_on_a_bar.py \
        --results_dir results/heat/lr_$lr/precond \
        --with_preconditioning \
        --iterate_callback_period 1 \
        --plot_period 1000 \
        --K_mean 64 \
        --sample_size_divisor 2 \
        --sample_size_interior $(python -c "print(16 * 1024)") \
        --sample_size_start $(python -c "print(4 * 1024)") \
        --sample_size_boundary $(python -c "print(4 * 1024)") \
        --prebasis_scaling_factor 2.0 \
        --precision 0.1 \
        --n_epochs 300 \
        --lr $lr
}

echo "Running heat equation experiment..."
heat_equation

echo "Running poisson equation on L-shaped domain experiment..."
poisson_L_domain

echo "Running HJB equation experiment..."
hjb_lqr