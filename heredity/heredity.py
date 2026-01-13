"""Estimate gene/trait probabilities for family members using Bayes' rule."""

import csv
import itertools
import sys

PROBS = {
    # Unconditional probabilities for having gene
    "gene": {2: 0.01, 1: 0.03, 0: 0.96},
    "trait": {
        # Probability of trait given two copies of gene
        2: {True: 0.65, False: 0.35},
        # Probability of trait given one copy of gene
        1: {True: 0.56, False: 0.44},
        # Probability of trait given no gene
        0: {True: 0.01, False: 0.99},
    },
    # Mutation probability
    "mutation": 0.01,
}


def main():
    """Compute posterior gene/trait probabilities for the provided CSV file."""

    if len(sys.argv) != 2:
        sys.exit("Usage: python heredity.py data.csv")
    people = load_data(sys.argv[1])

    probabilities = {
        person: {"gene": {2: 0, 1: 0, 0: 0}, "trait": {True: 0, False: 0}}
        for person in people
    }

    names = set(people)
    for have_trait in powerset(names):

        fails_evidence = any(
            (
                people[person]["trait"] is not None
                and people[person]["trait"] != (person in have_trait)
            )
            for person in names
        )
        if fails_evidence:
            continue

        for one_gene in powerset(names):
            for two_genes in powerset(names - one_gene):

                p = joint_probability(people, one_gene, two_genes, have_trait)
                update(probabilities, one_gene, two_genes, have_trait, p)

    normalize(probabilities)

    for person in people:
        print(f"{person}:")
        for field in probabilities[person]:
            print(f"  {field.capitalize()}:")
            for value in probabilities[person][field]:
                p = probabilities[person][field][value]
                print(f"    {value}: {p:.4f}")


def load_data(filename):
    """
    Load gene and trait data from a file into a dictionary.
    File assumed to be a CSV containing fields name, mother, father, trait.
    mother, father must both be blank, or both be valid names in the CSV.
    trait should be 0 or 1 if trait is known, blank otherwise.
    """
    data = dict()
    with open(filename) as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row["name"]
            data[name] = {
                "name": name,
                "mother": row["mother"] or None,
                "father": row["father"] or None,
                "trait": (
                    True
                    if row["trait"] == "1"
                    else False if row["trait"] == "0" else None
                ),
            }
    return data


def powerset(s):
    """
    Return a list of all possible subsets of set s.
    """
    s = list(s)
    return [
        set(s)
        for s in itertools.chain.from_iterable(
            itertools.combinations(s, r) for r in range(len(s) + 1)
        )
    ]


def joint_probability(people, one_gene, two_genes, have_trait):
    """Compute joint probability for a gene/trait assignment across all people."""

    probability = 1

    for person in people:
        father = people[person]["father"]
        mother = people[person]["mother"]
        genes = 1 if person in one_gene else 2 if person in two_genes else 0

        if (
            father is None and mother is None
        ):  # if there's no parents, use conditional prob
            gene_prob = PROBS["gene"][genes]
        else:
            # compute prob from parents
            parents = dict()
            for parent in [father, mother]:
                if parent in two_genes:
                    parents[parent] = 1 - PROBS["mutation"]
                elif parent in one_gene:
                    parents[parent] = 0.5
                else:
                    parents[parent] = PROBS["mutation"]

            # Gene inheritance logic
            if genes == 2:
                gene_prob = parents[father] * parents[mother]
            elif genes == 1:
                gene_prob = (parents[mother] * (1 - parents[father])) + (
                    parents[father] * (1 - parents[mother])
                )
            else:
                gene_prob = (1 - parents[father]) * (1 - parents[mother])

        # update probability = gene prob * trait prob
        probability *= gene_prob * PROBS["trait"][genes][person in have_trait]

    return probability


def update(probabilities, one_gene, two_genes, have_trait, p):
    """Add joint probability `p` into the running totals for each person."""
    for person in probabilities:
        genes = 1 if person in one_gene else 2 if person in two_genes else 0
        probabilities[person]["gene"][genes] += p
        probabilities[person]["trait"][person in have_trait] += p


def normalize(probabilities):
    """Normalize per-person probability distributions so each sums to 1."""
    for person in probabilities:
        total_genes = sum(probabilities[person]["gene"].values())
        for gene in probabilities[person]["gene"].keys():
            probabilities[person]["gene"][gene] /= total_genes

        total_traits = sum(probabilities[person]["trait"].values())
        for trait in probabilities[person]["trait"].keys():
            probabilities[person]["trait"][trait] /= total_traits


if __name__ == "__main__":
    main()
