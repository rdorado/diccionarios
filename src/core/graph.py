import sys
import graphviz

from preprocess import stopwords 


class BiGraph:
    def __init__(self):
        self.to = {}
        self.from_ = {}

class Graph:
    def __init__(self):
        self.nodes = {}
        self.tags = {}

    def query_rel(self, word1, word2, tag):
        # Logic to query relationships in the graph would go here.
        return self.nodes[word1][word2][tag]

    def add_relation(self, word1, word2, tag):
        if word1 not in self.nodes:
            self.nodes[word1] = {}
        if word2 not in self.nodes[word1]:
            self.nodes[word1][word2] = {}
        if tag not in self.nodes[word1][word2]:
            self.nodes[word1][word2][tag] = 0
        self.nodes[word1][word2][tag] += 1

        if tag not in self.tags:
            self.tags[tag] = {}
        if word1 not in self.tags[tag]:
            self.tags[tag][word1] = {}
        if word2 not in self.tags[tag][word1]:
            self.tags[tag][word1][word2] = 0
        self.tags[tag][word1][word2] += 1

    def subgraph(self, tag):
        subgraph = Graph()
        if tag in self.tags:
            for word1 in self.tags[tag]:
                for word2 in self.tags[tag][word1]:
                    subgraph.add_relation(word1, word2, "to")
                    subgraph.add_relation(word2, word1, "from")
        return subgraph

    def print_graph(self, tag, output_file):
        print("Creating graph for tag:", tag)
        dot = graphviz.Digraph(comment='My DAG', format='pdf')
        for word1 in self.tags[tag]:
            for word2 in self.tags[tag][word1]:
                if self.tags[tag][word1][word2] > 3:
                    dot.node(word1, word1)
                    dot.node(word2, word2)
                    dot.edge(word1, word2, label=str(self.tags[tag][word1][word2]))
        dot.render(output_file)

def create_bigraph(tagged_file_path, word1, word2):
    bigraph = BiGraph()
    # Logic to find words based on the query pattern would go here.
    try:
        with open(tagged_file_path, 'r', encoding='utf-8') as f:
            for line in f:
                 
                pairs = [tuple(pair.split('/')) for pair in line.strip().split()]
                #print(pairs)
                for i in range(len(pairs) - 1):
                    word1, tag1 = pairs[i]
                    word2, tag2 = pairs[i + 1]

                    if tag1 == "UNK" or tag2 == "UNK": continue

                    if word1 not in bigraph.nodes:
                        bigraph.nodes[word1] = {""}
                    if word2 not in bigraph.nodes[word1]:
                        bigraph.nodes[word1][word2] = 0
                    bigraph.nodes[word1][word2] += 1

    except Exception as e:
        print(f"Error processing file {tagged_file_path}: {e}")
        return {}
    return bigraph

def create_graph(tagged_file_path):
    graph = Graph()
    # Logic to find words based on the query pattern would go here.
    try:
        with open(tagged_file_path, 'r', encoding='utf-8') as f:
            for line in f:
                 
                pairs = [tuple(pair.split('/')) for pair in line.strip().split()]
                #print(pairs)
                for i in range(len(pairs) - 2):
                    word1, tag1 = pairs[i]
                    word2, tag2 = pairs[i + 1]
                    word3, tag3 = pairs[i + 2]

                    if tag2 == "UNK": continue
                    if tag1 != "UNK" or tag3 != "UNK": continue

                    graph.add_relation(word1, word3, tag2)

    except Exception as e:
        print(f"Error processing file {tagged_file_path}: {e}")
        return {}
    return graph

def query_graph(graph, pattern):
    graph.query_rel("word1", "word2", "TAG")

def main():

    if len(sys.argv) < 2:
        sys.exit(1)

    command = sys.argv[1]

    if command == "create":
        input_file = sys.argv[2]

        graph = create_graph(input_file)
        de_graph = graph.subgraph("DE")
        #graph.print_graph("DE", "DE")
    

if __name__ == "__main__":
    main()