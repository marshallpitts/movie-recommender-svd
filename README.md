# Predicting Movie Ratings with Low-Rank Matrices
![Test error of every model we built](figures/hero.png)

**Our iterative SVD model predicted 9,968 hidden movie ratings with an RMSE of 0.9286 stars, reducing prediction error by 2.71% compared with our strongest baseline.**

## The Question

Can you predict what someone will like from what everyone else likes?

We wanted to see whether patterns in existing movie ratings could help us predict ratings that a user has not given. We compared simple averages with low-rank matrix approximations to see whether SVD could improve these predictions.

## The Idea

We used the MovieLens 100K dataset, which contains 100,000 ratings from 943 users across 1,682 movies. We arranged the ratings into a matrix with one row per user and one column per movie. About 93.7% of the matrix is empty.

If movie preferences depend on a smaller number of hidden factors, we can approximate the ratings matrix using a low-rank matrix.

We first estimated a baseline using the overall average, user effects, and movie effects. We then applied singular value decomposition (SVD) to the remaining differences between the observed ratings and the baseline.

We used 90,032 ratings for training and held out 9,968 ratings for testing. Part of the training data was used for validation to select the rank before evaluating the models on the test set.

## Results
1. **SVD performed better when user and movie effects were removed first.**

The user and movie effects baseline had a test RMSE of 0.9545 stars. Filling missing ratings with movie averages before applying SVD produced an RMSE of 0.9742, which was worse than the baseline.

Based on our main validation comparison, we selected iterative SVD with rank 2, which achieved a final test RMSE of 0.9286, a 2.71% improvement over the baseline. Although the baseline plus low-rank deviations model with rank 15 had the lowest observed test RMSE of 0.9250, our model selection was based on validation performance rather than test performance.

![Validation RMSE across different SVD ranks](figures/rmse_vs_k.png)

2. **SVD learned patterns in movie preferences without being given genres.**

The third latent factor showed a contrast between science-fiction and action movies, such as Alien and Star Trek: First Contact, and musicals or family-oriented movies, such as The Sound of Music and Mary Poppins.

We also tested personalization using a hypothetical new user with 10 ratings. Six of the top 10 recommendations were shared between the baseline and personalized models, while four recommendations changed.

The predicted ratings for Fargo and Return of the Jedi increased by 0.34 stars, while The English Patient decreased by 0.36 stars compared with the baseline.

## Limitations

- About 93.7% of the ratings matrix is missing, so the model has limited information about many user and movie combinations.
- New users with few ratings may still receive recommendations similar to the most popular movies.
- Movies with few ratings have less information available for estimating reliable predictions.
- A lower RMSE does not necessarily mean that a user will enjoy every recommended movie.

## How to run it

Open any notebook in the `notebooks/` folder and click the "Open in Colab" button. Select Runtime > Run all. Each notebook downloads the MovieLens dataset if it is not already available.

The shared functions are located in `src/evaluate.py` and `src/models.py`. The Python package versions used for this project are listed in `requirements.txt`.

The notebooks are organized in the following order:

| Notebook | Description |
| --- | --- |
| [01_ratings_matrix.ipynb](notebooks/01_ratings_matrix.ipynb) | Builds the ratings matrix and examines missing ratings. |
| [02_baselines.ipynb](notebooks/02_baselines.ipynb) | Evaluates five baseline prediction methods. |
| [03_low_rank.ipynb](notebooks/03_low_rank.ipynb) | Compares SVD models and selects ranks using validation data. |
| [04_what_it_learned.ipynb](notebooks/04_what_it_learned.ipynb) | Examines latent factors and personalized recommendations. |
| [05_hero_figure.ipynb](notebooks/05_hero_figure.ipynb) | Summarizes the final test RMSE results. |

## Data and References

- MovieLens 100K, GroupLens Research: https://grouplens.org/datasets/movielens/100k/. The dataset is not included in this repository, as required by its license.
- F. M. Harper and J. A. Konstan (2015). The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems, 5(4).
- C. Eckart and G. Young (1936). The approximation of one matrix by another of lower rank. Psychometrika, 1, 211-218.

## Use of AI tools

ChatGPT was used to help review the project requirements, understand the purpose and importance of different recommendation models, and gain a better understanding of the Python code. It was also used to help identify inconsistencies in the reported RMSE values and improve code comments and documentation clarity.

## About

Marshall Pitts, Jaylen Graham, Kennedy Poag

MATH 344L: Applied Linear Algebra Lab

University of South Carolina, Fall 2026
