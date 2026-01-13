"""Compute PageRank scores using sampling and iterative methods."""

import os
import random
import re
import sys

DAMPING = 0.85
SAMPLES = 10000


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python pagerank.py corpus")
    corpus = crawl(sys.argv[1])
    ranks = sample_pagerank(corpus, DAMPING, SAMPLES)
    print(f"PageRank Results from Sampling (n = {SAMPLES})")
    for page in sorted(ranks):
        print(f"  {page}: {ranks[page]:.4f}")
    ranks = iterate_pagerank(corpus, DAMPING)
    print(f"PageRank Results from Iteration")
    for page in sorted(ranks):
        print(f"  {page}: {ranks[page]:.4f}")


def crawl(directory):
    """
    Parse a directory of HTML pages and check for links to other pages.
    Return a dictionary where each key is a page, and values are
    a list of all other pages in the corpus that are linked to by the page.
    """
    pages = dict()

    # Extract all links from HTML files
    for filename in os.listdir(directory):
        if not filename.endswith(".html"):
            continue
        with open(os.path.join(directory, filename)) as f:
            contents = f.read()
            links = re.findall(r"<a\s+(?:[^>]*?)href=\"([^\"]*)\"", contents)
            pages[filename] = set(links) - {filename}

    # Only include links to other pages in the corpus
    for filename in pages:
        pages[filename] = set(link for link in pages[filename] if link in pages)

    return pages


def transition_model(corpus, page, damping_factor):
    """
    Return probability distribution for next page given current page.

    If the current page has no outgoing links, treat it as linking to every
    page in the corpus (including itself).
    """
    pages = list(corpus.keys())
    links = corpus[page] if corpus[page] else set(pages)

    probabilities = {target: (1 - damping_factor) / len(pages) for target in pages}

    for target in links:
        probabilities[target] += damping_factor / len(links)

    return probabilities


def sample_pagerank(corpus, damping_factor, n):
    """
    Return PageRank values for each page by sampling `n` pages
    according to transition model, starting with a page at random.

    Return a dictionary where keys are page names, and values are
    their estimated PageRank value (a value between 0 and 1). All
    PageRank values should sum to 1.
    """
    pagerank = {page: 0 for page in corpus}

    current_page = random.choice(list(corpus))

    for _ in range(n):
        pagerank[current_page] += 1

        transition_probs = transition_model(corpus, current_page, damping_factor)
        current_page = random.choices(
            population=list(transition_probs.keys()),
            weights=list(transition_probs.values()),
            k=1,
        )[0]

    for page in pagerank:
        pagerank[page] /= n

    return pagerank


def iterate_pagerank(corpus, damping_factor):
    """
    Return PageRank values for each page by iteratively updating
    PageRank values until convergence.

    Return a dictionary where keys are page names, and values are
    their estimated PageRank value (a value between 0 and 1). All
    PageRank values should sum to 1.
    """
    num_pages = len(corpus)
    pagerank = {page: 1 / num_pages for page in corpus}

    while True:
        new_pagerank = {}

        for page in corpus:
            rank = (1 - damping_factor) / num_pages

            for linking_page in corpus:
                links = corpus[linking_page] or set(corpus.keys())
                if page in links:
                    rank += damping_factor * (pagerank[linking_page] / len(links))

            new_pagerank[page] = rank

        delta = max(abs(new_pagerank[page] - pagerank[page]) for page in pagerank)
        pagerank = new_pagerank

        if delta < 0.001:
            break

    return pagerank


if __name__ == "__main__":
    main()
