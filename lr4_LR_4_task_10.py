
import argparse
import json
from LR_4_task_9 import pearson_score

def build_arg_parser():
    parser = argparse.ArgumentParser(description='Пошук користувачів зі схожими уподобаннями')
    parser.add_argument('--user', required=True, help='Імʼя користувача')
    parser.add_argument('--num-users', type=int, default=3, help='Кількість користувачів')
    return parser

def find_similar_users(dataset, user, num_users):
    if user not in dataset:
        raise TypeError('Cannot find ' + user + ' in the dataset')

    scores = []
    for other_user in dataset:
        if other_user == user:
            continue
        score = pearson_score(dataset, user, other_user)
        scores.append((other_user, score))

    scores.sort(key=lambda item: item[1], reverse=True)
    return scores[:num_users]

if __name__ == '__main__':
    args = build_arg_parser().parse_args()
    with open('ratings.json', 'r', encoding='utf-8') as f:
        data = json.load(f)

    similar_users = find_similar_users(data, args.user, args.num_users)
    print(f'Similar users for {args.user}:')
    for name, score in similar_users:
        print(f'{name}: {score:.4f}')
