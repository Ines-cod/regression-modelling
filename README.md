# Regression modelling

When does a straight line miss a pattern in the data? This statistical learning lab compares ordinary least squares, interactions and polynomial terms using the Boston and Carseats teaching datasets from ISLP.

[Explore the notebook](3.6-linear-regression.ipynb) · [View the Python script](lab1.py)

## What to look for

- Compare residual plots before and after adding a quadratic term. A curve in the residuals suggests the linear fit missed structure.
- Use variance inflation factors to investigate predictors that carry overlapping information.
- Examine how the Carseats sales model allows the effect of price to vary with age.

## Run the lab

Install the teaching package and notebook dependencies in a fresh Python environment.

```sh
python -m pip install ISLP numpy pandas matplotlib statsmodels jupyterlab
jupyter lab
```

Open the notebook from the repository root. The Python script also contains interactive expressions intended for inspection in a notebook or REPL.

Adapted from the linear regression lab in *An Introduction to Statistical Learning with Applications in Python*. These historical teaching datasets are used for statistical practice only.
