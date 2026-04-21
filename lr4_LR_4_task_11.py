
import argparse
import json
from LR_4_task_9 import pearson_score

def build_arg_parser():
    parser = argparse.ArgumentParser(description='Рекомендаційна система фільмів')
    parser.add_argument('--user', required=True, help='Імʼя користувача')
    return parser

def get_recommendations(dataset, input_user):
    if input_user not in dataset:
        raise TypeError('Cannot find ' + input_user + ' in the dataset')

    total_scores = {}
    similarity_sums = {}

    for user in dataset:
        if user == input_user:
            continue

        similarity = pearson_score(dataset, input_user, user)
        if similarity <= 0:
            continue

        for item in dataset[user]:
            if item not in dataset[input_user]:
                total_scores.setdefault(item, 0)
                total_scores[item] += dataset[user][item] * similarity

                similarity_sums.setdefault(item, 0)
                similarity_sums[item] += similarity

    if not total_scores:
        return []

    movie_ranks = []
    for item, total_score in total_scores.items():
        movie_ranks.append((item, total_score / similarity_sums[item]))

    movie_ranks.sort(key=lambda x: x[1], reverse=True)
    return movie_ranks

if __name__ == '__main__':
    args = build_arg_parser().parse_args()
    with open('ratings.json', 'r', encoding='utf-8') as f:
        data = json.load(f)

    recommendations = get_recommendations(data, args.user)
    print(f'Recommendations for {args.user}:')
    if not recommendations:
        print('No recommendations possible')
    else:
        for movie, score in recommendations:
            print(f'{movie}: {score:.4f}')
