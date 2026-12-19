

class Graph:

    def __init__(self):
        self.current_id = 0
        self.nodes = {}
        self.to_edges = {}
        self.from_edges = {}

    def add_node(self, node_id):
        if node_id not in self.nodes:
            self.nodes[node_id] = self.current_id
            self.to_edges[node_id] = []
            self.from_edges[node_id] = []
            self.current_id += 1

    def add_edge(self, from_node, to_node, weight=1):
        from_node_id = None
        to_node_id = None

        if from_node not in self.nodes:
            self.add_node(from_node)
            from_node_id = self.nodes[from_node]

        if to_node not in self.nodes:
            self.add_node(to_node)
            to_node_id = self.nodes[to_node]

        if to_node_id not in self.from_edges[from_node_id]:
            self.from_edges[from_node_id].append(to_node_id)
 
        if from_node_id not in self.to_edges[to_node_id]:
            self.to_edges[to_node_id].append(from_node_id)

