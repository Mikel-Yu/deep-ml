def final_grade(scores, weights):
    # scores: one per piece of work, e.g. [80, 90, 70]
    # weights: how much each one counts, e.g. [20, 30, 50]
    # return one final grade
    total_score = 0
    total_weight = sum(weights)
    for score, weight in zip(scores, weights):
        total_score += score * (weight / total_weight)
    return total_score


