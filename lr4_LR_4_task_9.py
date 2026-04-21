
import argparse
import json
import math

def build_arg_parser():
    parser = argparse.ArgumentParser(description='Обчислення оцінок подібності')
    parser.add_argument('--user1', required=True, help='Імʼя першого користувача')
    parser.add_argument('--user2', required=True, help='Імʼя другого користувача')
    parser.add_argument('--score-type', required=True, choices=['euclidean', 'pearson'],
                        help='Тип оцінки подібності')
    return parser

def euclidean_score(dataset, user1, user2):
    if user1 not in dataset or user2 not in dataset:
        raise TypeError('Cannot find ' + user1 + ' or ' + user2)

    common_movies = {item for item in dataset[user1] if item in dataset[user2]}
    if not common_movies:
        return 0

    squared_diff = []
    for item in common_movies:
        squared_diff.append(pow(dataset[user1][item] - dataset[user2][item], 2))

    return 1 / (1 + math.sqrt(sum(squared_diff)))

def pearson_score(dataset, user1, user2):
    if user1 not in dataset or user2 not in dataset:
        raise TypeError('Cannot find ' + user1 + ' or ' + user2)

    common_movies = [item for item in dataset[user1] if item in dataset[user2]]
    num_ratings = len(common_movies)
    if num_ratings == 0:
        return 0

    user1_sum = sum(dataset[user1][item] for item in common_movies)
    user2_sum = sum(dataset[user2][item] for item in common_movies)

    user1_squared_sum = sum(pow(dataset[user1][item], 2) for item in common_movies)
    user2_squared_sum = sum(pow(dataset[user2][item], 2) for item in common_movies)

    product_sum = sum(dataset[user1][item] * dataset[user2][item] for item in common_movies)

    sxy = product_sum - (user1_sum * user2_sum / num_ratings)
    sxx = user1_squared_sum - pow(user1_sum, 2) / num_ratings
    syy = user2_squared_sum - pow(user2_sum, 2) / num_ratings

    if sxx * syy == 0:
        return 0

    return sxy / math.sqrt(sxx * syy)

if __name__ == '__main__':
    args = build_arg_parser().parse_args()
    with open('ratings.json', 'r', encoding='utf-8') as f:
        data = json.load(f)

    if args.score_type == 'euclidean':
        score = euclidean_score(data, args.user1, args.user2)
    else:
        score = pearson_score(data, args.user1, args.user2)

    print(f'{args.score_type} score between {args.user1} and {args.user2}: {score:.4f}')
