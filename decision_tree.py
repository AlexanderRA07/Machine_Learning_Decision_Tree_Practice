#-------------------------------------------------------------------------
# AUTHOR: Alexander Albert
# FILENAME: decision_tree_custom.py
# SPECIFICATION: Generate a clear decision tree with explicit branch labels
# FOR: CS 4210- Assignment #1
# TIME SPENT: 2-3 days
#-----------------------------------------------------------*/

#IMPORTANT NOTE: DO NOT USE ANY ADVANCED PYTHON LIBRARY TO COMPLETE THIS CODE SUCH AS numpy OR pandas. You have to work here only with standard
# dictionaries, lists, and arrays

#importing some Python libraries
from sklearn import tree
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import csv
import argparse

# ==============================================================================
# Declare default parameters
# ==============================================================================
DEFAULT_DATA = 'contact_lens.csv'
DEFAULT_DEPTH = 2
DEFAULT_CRITERION = 'entropy'

# ==============================================================================
# Parse command-line arguments
# ==============================================================================
parser = argparse.ArgumentParser(
    description='Decision Tree Classifier with Clear Visualization',
    formatter_class=argparse.ArgumentDefaultsHelpFormatter
)

parser.add_argument('--depth', type=int, default=DEFAULT_DEPTH, help='Maximum depth of the decision tree')
parser.add_argument('--criterion', choices=['entropy', 'gini'], default=DEFAULT_CRITERION, help='Impurity measure')
parser.add_argument('--data', type=str, default=DEFAULT_DATA, help='Path to input CSV file')
parser.add_argument('--output', type=str, default='decision_tree.png', help='Output filename')
parser.add_argument('--no-display', action='store_true', help='Save only, do not display')

args = parser.parse_args()

TREE_DEPTH = args.depth
CRITERION = args.criterion
CSV_FILENAME = args.data
OUTPUT_FILE = args.output

# ==============================================================================
# Load and encode data
# ==============================================================================

db = []
X = []
Y = []

with open(CSV_FILENAME, 'r') as csvfile:
    reader = csv.reader(csvfile)
    header = None
    for i, row in enumerate(reader):
        if i == 0: 
            header = row
        else:
            db.append(row)

# Encode features
feature_encodings = []
num_features = len(db[0]) - 1

for feature_idx in range(num_features):
    unique_values = list(set(row[feature_idx] for row in db))
    encoding_dict = {value: idx for idx, value in enumerate(sorted(unique_values))}
    feature_encodings.append(encoding_dict)

for row in db:
    encoded_row = []
    for feature_idx in range(num_features):
        encoded_value = feature_encodings[feature_idx][row[feature_idx]]
        encoded_row.append(encoded_value)
    X.append(encoded_row)

# Encode class labels
class_values = list(set(row[-1] for row in db))
class_encoding = {value: idx for idx, value in enumerate(sorted(class_values))}

for row in db:
    Y.append(class_encoding[row[-1]])

# Train decision tree
clf = tree.DecisionTreeClassifier(criterion=CRITERION, max_depth=TREE_DEPTH)
clf = clf.fit(X, Y)

# Print info
print("\n" + "="*60)
print("DECISION TREE RESULTS")
print("="*60)
print(f"Dataset: {CSV_FILENAME}")
print(f"Samples: {len(db)}, Features: {num_features}")
print(f"Depth: {TREE_DEPTH}, Criterion: {CRITERION}")
print("="*60 + "\n")

# ==============================================================================
# Custom clear visualization
# ==============================================================================

feature_names = header[:-1]
class_names = sorted(class_values)

# Create reverse encoding dictionaries
reverse_encodings = []
for encoding_dict in feature_encodings:
    reverse_dict = {v: k for k, v in encoding_dict.items()}
    reverse_encodings.append(reverse_dict)

# Get tree structure
tree_structure = clf.tree_
children_left = tree_structure.children_left
children_right = tree_structure.children_right
feature = tree_structure.feature
threshold = tree_structure.threshold
values = tree_structure.value
n_node_samples = tree_structure.n_node_samples

def get_branch_labels(node_id):
    """Get clear labels for branches from a node"""
    if children_left[node_id] == children_right[node_id]:
        return None, None
    
    feature_idx = feature[node_id]
    threshold_val = threshold[node_id]
    
    # Get categories for each branch
    left_cats = [reverse_encodings[feature_idx][i] 
                for i in sorted(reverse_encodings[feature_idx].keys()) 
                if i <= threshold_val]
    right_cats = [reverse_encodings[feature_idx][i] 
                 for i in sorted(reverse_encodings[feature_idx].keys()) 
                 if i > threshold_val]
    
    return left_cats, right_cats

# Print text tree with clear labels
print("Decision Tree Structure:")
print("="*60)

def print_tree(node_id, depth=0, branch_label=""):
    indent = "  " * depth
    
    if children_left[node_id] == children_right[node_id]:  # Leaf
        class_idx = values[node_id].argmax()
        prediction = class_names[class_idx]
        samples = n_node_samples[node_id]
        print(f"{indent}{branch_label}→ RECOMMEND: {prediction.upper()} ({samples} samples)")
    else:  # Decision node
        feature_idx = feature[node_id]
        feature_name = feature_names[feature_idx]
        samples = n_node_samples[node_id]
        
        left_cats, right_cats = get_branch_labels(node_id)
        
        if branch_label:
            print(f"{indent}{branch_label}")
        print(f"{indent}Check: {feature_name.upper()} ({samples} samples)")
        
        # Left branch
        left_label = " or ".join(left_cats)
        print_tree(children_left[node_id], depth + 1, f"├─ If {left_label}:")
        
        # Right branch
        right_label = " or ".join(right_cats)
        print_tree(children_right[node_id], depth + 1, f"└─ If {right_label}:")

print_tree(0)
print("="*60 + "\n")

# ==============================================================================
# Matplotlib visualization with explicit labels
# ==============================================================================

fig, ax = plt.subplots(figsize=(16, 12))
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis('off')

# Colors
color_yes = '#7fbf7b'  # Green for Yes
color_no = '#f4a582'   # Red/Orange for No
color_decision = '#f0f0f0'  # Light gray for decision nodes

def draw_node(ax, x, y, text, is_leaf=False, prediction=None):
    """Draw a single node"""
    if is_leaf:
        color = color_yes if prediction == 'Yes' else color_no
        box = patches.FancyBboxPatch((x-0.6, y-0.3), 1.2, 0.6, 
                                      boxstyle="round,pad=0.1", 
                                      facecolor=color, edgecolor='black', linewidth=2)
    else:
        box = patches.FancyBboxPatch((x-0.8, y-0.35), 1.6, 0.7, 
                                      boxstyle="round,pad=0.1", 
                                      facecolor=color_decision, edgecolor='black', linewidth=2)
    ax.add_patch(box)
    ax.text(x, y, text, ha='center', va='center', fontsize=11, fontweight='bold')

def draw_edge(ax, x1, y1, x2, y2, label):
    """Draw an edge with a label"""
    ax.plot([x1, x2], [y1, y2], 'k-', linewidth=2)
    mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
    
    # Add white background for label
    bbox_props = dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='black', linewidth=1)
    ax.text(mid_x, mid_y, label, ha='center', va='center', 
            fontsize=10, bbox=bbox_props, fontweight='bold')

def visualize_tree_custom(node_id, x, y, width, depth=0):
    """Recursively visualize the tree"""
    if children_left[node_id] == children_right[node_id]:  # Leaf
        class_idx = values[node_id].argmax()
        prediction = class_names[class_idx]
        samples = n_node_samples[node_id]
        draw_node(ax, x, y, f"RECOMMEND\n{prediction.upper()}\n({samples} samples)", 
                 is_leaf=True, prediction=prediction)
        return
    
    # Decision node
    feature_idx = feature[node_id]
    feature_name = feature_names[feature_idx]
    samples = n_node_samples[node_id]
    
    draw_node(ax, x, y, f"{feature_name.upper()}\n({samples} samples)", is_leaf=False)
    
    # Get branch labels
    left_cats, right_cats = get_branch_labels(node_id)
    left_label = "\n".join(left_cats) if len(left_cats) <= 2 else f"{left_cats[0]}..."
    right_label = "\n".join(right_cats) if len(right_cats) <= 2 else f"{right_cats[0]}..."
    
    # Draw children
    y_child = y - 2.5
    x_left = x - width
    x_right = x + width
    
    # Left branch
    draw_edge(ax, x, y-0.35, x_left, y_child+0.35, left_label)
    visualize_tree_custom(children_left[node_id], x_left, y_child, width/2, depth+1)
    
    # Right branch
    draw_edge(ax, x, y-0.35, x_right, y_child+0.35, right_label)
    visualize_tree_custom(children_right[node_id], x_right, y_child, width/2, depth+1)

# Draw the tree
visualize_tree_custom(0, 5, 8.5, 2.5)

plt.title(f'Contact Lens Recommendation Decision Tree\n(Depth={TREE_DEPTH}, Criterion={CRITERION})', 
          fontsize=16, fontweight='bold', pad=20)

# Add legend
legend_elements = [
    patches.Patch(facecolor=color_yes, edgecolor='black', label='Recommended: YES'),
    patches.Patch(facecolor=color_no, edgecolor='black', label='Recommended: NO'),
    patches.Patch(facecolor=color_decision, edgecolor='black', label='Decision Point')
]
ax.legend(handles=legend_elements, loc='upper right', fontsize=11, framealpha=0.9)

plt.tight_layout()
plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches='tight')
print(f"✓ Decision tree visualization saved to: {OUTPUT_FILE}\n")

if not args.no_display:
    plt.show()
