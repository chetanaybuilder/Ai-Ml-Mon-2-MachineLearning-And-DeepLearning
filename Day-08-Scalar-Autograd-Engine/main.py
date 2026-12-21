# ==========================================
# DAY 8 — SCALAR AUTOGRAD ENGINE
# ==========================================


# 1. CREATE COMPUTATIONAL GRAPH

def create_graph():
    return {
        "nodes": {}
    }


# 2. CREATE NODES

def add_node(graph, name, value=None):

    graph["nodes"][name] = {
        "value": value,
        "grad": 0,
        "inputs": [],
        "operation": None
    }


# 3. CONNECT NODES

def connect(graph, output, inputs, operation):

    node = graph["nodes"][output]

    node["inputs"] = inputs
    node["operation"] = operation


# 4. FORWARD OPERATIONS

def add(a, b):
    return a + b


def multiply(a, b):
    return a * b


# 5. FORWARD PROPAGATION

def forward(graph, name):

    node = graph["nodes"][name]

    # Input node
    if node["operation"] is None:
        return node["value"]

    # Get input values
    a = forward(graph, node["inputs"][0])
    b = forward(graph, node["inputs"][1])

    # Perform operation
    if node["operation"] == "add":
        node["value"] = add(a, b)

    elif node["operation"] == "multiply":
        node["value"] = multiply(a, b)

    return node["value"]


# 6. BACKWARD MATHEMATICAL RULES

def backward_add(grad):

    grad_a = grad
    grad_b = grad

    return grad_a, grad_b


def backward_multiply(grad, a, b):

    grad_a = grad * b
    grad_b = grad * a

    return grad_a, grad_b


# 7. RESET GRADIENTS

def reset_grad(graph):

    for node in graph["nodes"].values():
        node["grad"] = 0


# 8. BACKWARD PROPAGATION

def backward(graph, output):

    # Reset old gradients
    reset_grad(graph)

    # Initialize output gradient
    graph["nodes"][output]["grad"] = 1

    # Reverse traversal
    for name in reversed(list(graph["nodes"].keys())):

        node = graph["nodes"][name]

        # Skip input nodes
        if node["operation"] is None:
            continue

        # Get input names
        a_name = node["inputs"][0]
        b_name = node["inputs"][1]

        # Get input values
        a = graph["nodes"][a_name]["value"]
        b = graph["nodes"][b_name]["value"]

        # Apply backward rules
        if node["operation"] == "add":

            grad_a, grad_b = backward_add(
                node["grad"]
            )

        elif node["operation"] == "multiply":

            grad_a, grad_b = backward_multiply(
                node["grad"], a, b
            )

        else:
            raise ValueError("Unknown operation")

        # Accumulate gradients
        graph["nodes"][a_name]["grad"] += grad_a
        graph["nodes"][b_name]["grad"] += grad_b


# ==========================================
# 9. BUILD COMPUTATIONAL GRAPH
# ==========================================

graph = create_graph()

# Create input and output nodes
add_node(graph, "a", 3)
add_node(graph, "b", 2)
add_node(graph, "c", 4)
add_node(graph, "d")
add_node(graph, "z")

# Connect operations
connect(graph, "d", ["a", "b"], "add")
connect(graph, "z", ["d", "c"], "multiply")


# ==========================================
# 10. RUN FORWARD PROPAGATION
# ==========================================

result = forward(graph, "z")

print("\nFORWARD PROPAGATION")
print("-------------------")
print("Output:", result)


# ==========================================
# 11. RUN BACKWARD PROPAGATION
# ==========================================

backward(graph, "z")

print("\nBACKWARD PROPAGATION")
print("--------------------")

for name, node in graph["nodes"].items():

    print(
        name,
        "| Value:", node["value"],
        "| Gradient:", node["grad"]
    )