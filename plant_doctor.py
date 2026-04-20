# =============================================================================
# Plant Doctor — Fuzzy Logic Plant Disease Diagnoser
# =============================================================================
#
# A Mamdani Fuzzy Inference System (FIS) that diagnoses common fungal leaf
# diseases from five observable symptom inputs rated on a 0–10 severity scale.
#
# Inference pipeline:
#   1. Fuzzification      — map crisp inputs to fuzzy membership values
#   2. Rule evaluation    — fire all 25 rules using the min (AND) operator
#   3. Implication        — clip each output MF at the rule's firing strength
#   4. Aggregation        — combine all clipped MFs with max
#   5. Defuzzification    — convert aggregated shape to a crisp score (centroid)
#
# Knowledge source:
#   Jain, A. et al. (2019). A review of plant leaf fungal diseases and its
#   environment speciation. Bioengineered, 10(1), 409–424.
#   https://doi.org/10.1080/21655979.2019.1649520
#
# Dependencies: numpy, scikit-fuzzy, matplotlib
# =============================================================================

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt


# =============================================================================
# SECTION 1 — LINGUISTIC VARIABLES & MEMBERSHIP FUNCTIONS
# =============================================================================
#
# Each input symptom is rated on a 0–10 integer scale:
#   0  = symptom completely absent
#   10 = symptom at maximum severity
#
# Three fuzzy sets are defined per input variable using triangular MFs (trimf):
#   low    = trimf(x, [0, 0, 5])   — peaks at 0, fully absent by 5
#   medium = trimf(x, [0, 5, 10])  — peaks at 5
#   high   = trimf(x, [5, 10, 10]) — peaks at 10, full severity
#
# Triangular MFs were chosen for their:
#   - Intuitive semantics (a clear "most typical" peak value)
#   - Computational efficiency (piecewise-linear, no expensive functions)
#   - Natural symmetry around the mid-point of each fuzzy region

# --- Input Variables (Antecedents) ---

spotting = ctrl.Antecedent(np.arange(0, 11, 1), 'spotting')
# Spotting: presence and severity of spots on leaves (any colour or texture)

discoloration = ctrl.Antecedent(np.arange(0, 11, 1), 'discoloration')
# Discoloration: widespread yellowing (chlorosis), browning, or other
# unnatural colour change — distinct from localised spots

lesions = ctrl.Antecedent(np.arange(0, 11, 1), 'lesions')
# Lesions: larger, defined damaged areas — circular, angular, or irregular
# patches that are typically more severe than spots

coating = ctrl.Antecedent(np.arange(0, 11, 1), 'coating')
# Coating: any substance growing on the leaf surface — powdery, dusty,
# or downy/fuzzy growth (key indicator of mildew diseases)

wilting = ctrl.Antecedent(np.arange(0, 11, 1), 'wilting')
# Wilting: drooping, loss of rigidity, or a "scorched" appearance —
# the plant or its leaves losing structural integrity

# --- Output Variable (Consequent) ---

disease = ctrl.Consequent(np.arange(0, 101, 1), 'disease')
# Disease: a 0–100 scale where different segments map to each diagnosis.
# The crisp output score is compared against each disease's MF to pick
# the most likely diagnosis.

# --- Auto-generate 3-level MFs for all inputs ---
# automf(names=[...]) creates low/medium/high trimf sets automatically
# using the universe of discourse bounds

spotting.automf(names=['low', 'medium', 'high'])
discoloration.automf(names=['low', 'medium', 'high'])
lesions.automf(names=['low', 'medium', 'high'])
coating.automf(names=['low', 'medium', 'high'])
wilting.automf(names=['low', 'medium', 'high'])

# --- Output MFs: one triangular region per disease on the 0–100 scale ---
# Each disease occupies a non-overlapping triangular peak, spaced so that
# the centroid score can be unambiguously mapped back to a disease label.

disease['Downy Mildew']  = fuzz.trimf(disease.universe, [0,  10, 20])
disease['Fire Blight']   = fuzz.trimf(disease.universe, [15, 25, 35])
disease['Leaf Blight']   = fuzz.trimf(disease.universe, [30, 40, 50])
disease['Early Blight']  = fuzz.trimf(disease.universe, [45, 55, 65])
disease['Late Blight']   = fuzz.trimf(disease.universe, [60, 70, 80])
disease['Leaf Rust']     = fuzz.trimf(disease.universe, [75, 85, 95])
disease['Powdery Mildew']= fuzz.trimf(disease.universe, [90, 95, 100])


# =============================================================================
# SECTION 2 — RULE BASE (Knowledge Extracted from Jain et al., 2019)
# =============================================================================
#
# All 25 rules are derived from symptom descriptions in Table 1 (pp. 5–6)
# and the "Emerging plant leaf fungal diseases" section (pp. 9–10) of the
# source paper. See the project report for full per-rule justifications.
#
# Rule syntax:  ctrl.Rule(antecedent_condition, consequent_disease)
# AND operator: & (maps to the min t-norm under Mamdani inference)

# --- Downy Mildew rules ---
# Key symptoms: "Pale yellow to whitish discolorations", "angular yellowish
# lesions", "greyish/beige downy tufts" (Table 1; p. 10)

rule1 = ctrl.Rule(
    discoloration['high'] & coating['low'],
    disease['Downy Mildew']
)
# R1: High discoloration without a coating distinguishes the yellowing of
# Downy Mildew from Powdery Mildew (which has high coating).

rule8 = ctrl.Rule(
    coating['high'] & discoloration['medium'],
    disease['Downy Mildew']
)
# R8: Visible "greyish downy tufts" (high coating) alongside yellow patches
# (medium discoloration) — classic combined presentation.

rule9 = ctrl.Rule(
    lesions['medium'] & discoloration['medium'],
    disease['Downy Mildew']
)
# R9: "Angular, yellowish lesions" (medium lesions + medium discoloration).

rule16 = ctrl.Rule(
    lesions['medium'] & discoloration['high'],
    disease['Downy Mildew']
)
# R16: Stronger version of R9 — yellow patches (high discoloration) with
# visible lesions (medium), as described on p. 10.

# --- Fire Blight rules ---
# Key symptoms: "'scorched' appearance", "First leafs turn yellow-brown
# and after that all are dying" (Table 1; p. 9)

rule2 = ctrl.Rule(
    discoloration['high'] & wilting['high'],
    disease['Fire Blight']
)
# R2: Textbook Fire Blight — heavy yellowing/browning + plant dying.

rule7 = ctrl.Rule(
    wilting['high'] & lesions['low'],
    disease['Fire Blight']
)
# R7: Scorched wilting dominant, before distinct lesions form.

rule12 = ctrl.Rule(
    wilting['high'],
    disease['Fire Blight']
)
# R12: Severe wilting alone is a near-certain indicator of Fire Blight.

rule14 = ctrl.Rule(
    wilting['medium'] & discoloration['high'],
    disease['Fire Blight']
)
# R14: Developing stage — intense discoloration, not yet fully wilted.
# Also captures Fusarium Wilt-like presentation.

rule22 = ctrl.Rule(
    wilting['high'] & discoloration['medium'],
    disease['Fire Blight']
)
# R22: Plant dying (high wilting) but discoloration not yet at peak.

# --- Leaf Blight rules ---
# Key symptoms: "Brownish spotting on leaf", "Light-brown spots circular",
# "tan elongated lesions", "tips/margins chlorotic, dark-brown patches" (p. 9)

rule3 = ctrl.Rule(
    spotting['high'] & lesions['medium'],
    disease['Leaf Blight']
)
# R3: Brownish spotting expanding into dark-brown patches.

rule5 = ctrl.Rule(
    lesions['high'] & discoloration['low'],
    disease['Leaf Blight']
)
# R5: Severe distinct patches without generalised yellowing — damage is
# localised, ruling out systemic diseases.

rule11 = ctrl.Rule(
    spotting['high'] & lesions['medium'],
    disease['Leaf Blight']
)
# R11: Reinforces R3 — brownish spots merging into defined lesions.

rule19 = ctrl.Rule(
    spotting['medium'] & discoloration['medium'],
    disease['Leaf Blight']
)
# R19: "Tips and margins chlorotic" (medium discoloration) with moderate
# spotting — early Leaf Blight presentation.

rule20 = ctrl.Rule(
    lesions['high'] & spotting['medium'],
    disease['Leaf Blight']
)
# R20: Large patches dominant, with some residual spotting visible.

# --- Early Blight rules ---
# Key symptoms: "circular lesions with concentric rings / bullseye pattern",
# "small brown spots" (Table 1; p. 10)

rule4 = ctrl.Rule(
    spotting['medium'] & lesions['high'],
    disease['Early Blight']
)
# R4: Fully-formed bullseye lesions (high) from initial small spots (medium).

rule15 = ctrl.Rule(
    lesions['high'] & spotting['high'],
    disease['Early Blight']
)
# R15: Severe case — numerous small spots (high) AND large concentric
# ring lesions (high).

rule21 = ctrl.Rule(
    spotting['high'] & lesions['low'],
    disease['Early Blight']
)
# R21: Very early onset — dense small brown spots before lesion rings form.

# --- Late Blight rules ---
# Key symptoms: "Pale green spots", "green and gray spots" (Table 1; p. 10)

rule6 = ctrl.Rule(
    discoloration['medium'] & lesions['low'],
    disease['Late Blight']
)
# R6: Early presentation — pale/grey-green discoloration (medium) with no
# significant necrotic lesions yet.

# --- Leaf Rust rules ---
# Key symptoms: "Rusty/orange pustules", "yellow-black-brown spots",
# "red-orange spore masses", local swelling (Table 1; p. 10)

rule10 = ctrl.Rule(
    lesions['high'] & wilting['low'],
    disease['Leaf Rust']
)
# R10: Gall Rust presentation — severe local swelling/lesions without wilting.

rule13 = ctrl.Rule(
    spotting['high'] & lesions['low'],
    disease['Leaf Rust']
)
# R13: Initial onset — "white slightly raised spots" (high spotting) before
# full pustules develop (low lesions).

rule17 = ctrl.Rule(
    coating['medium'] & spotting['high'],
    disease['Leaf Rust']
)
# R17: Rusty pustules (high spotting) with a textured spore coating (medium).

rule23 = ctrl.Rule(
    coating['high'] & spotting['high'],
    disease['Leaf Rust']
)
# R23: Classic severe Leaf Rust — pustules "covered with red-orange spore masses".

rule24 = ctrl.Rule(
    spotting['high'] & discoloration['high'],
    disease['Leaf Rust']
)
# R24: "Yellow black brown spots" — both high spotting and high discoloration,
# as described for Rose Rust in Table 1.

# --- Powdery Mildew rules ---
# Key symptoms: "dusty white-yellow-grey coating on leaf surface",
# "fine white to grayish powdery mycelial mass" (Table 1; p. 10)

rule18 = ctrl.Rule(
    spotting['medium'] & coating['high'],
    disease['Powdery Mildew']
)
# R18: Patchy dusty coating (high coating) appearing in spot-like regions
# (medium spotting) before fully covering the leaf.

rule25 = ctrl.Rule(
    coating['high'],
    disease['Powdery Mildew']
)
# R25: The single most defining Powdery Mildew symptom — a high coating alone
# is a near-certain diagnosis. No other disease produces it as strongly.


# =============================================================================
# SECTION 3 — CONTROL SYSTEM ASSEMBLY
# =============================================================================
#
# The ControlSystem collects all rules into a single inference engine.
# ControlSystemSimulation provides the run-time interface for feeding
# crisp inputs and reading the defuzzified output.

disease_ctrl = ctrl.ControlSystem([
    rule1,  rule2,  rule3,  rule4,  rule5,
    rule6,  rule7,  rule8,  rule9,  rule10,
    rule11, rule12, rule13, rule14, rule15,
    rule16, rule17, rule18, rule19, rule20,
    rule21, rule22, rule23, rule24, rule25
])

diagnoser = ctrl.ControlSystemSimulation(disease_ctrl)


# =============================================================================
# SECTION 4 — HELPER FUNCTIONS
# =============================================================================

def get_validated_input(prompt, min_val=0, max_val=10):
    """
    Prompt the user for a float in [min_val, max_val].
    Loops until a valid value is entered — handles non-numeric input gracefully.
    """
    while True:
        try:
            value = float(input(prompt))
            if min_val <= value <= max_val:
                return value
            else:
                print(f"  ⚠  Please enter a number between {min_val} and {max_val}.")
        except ValueError:
            print("  ⚠  Invalid input. Please enter a number.")


def visualize_membership_functions():
    """
    Display matplotlib plots for all input and output membership functions.
    Useful for understanding how the fuzzy sets partition the input/output space.
    Call this before running the diagnosis to inspect the system's configuration.
    """
    print("\n📊  Displaying membership function plots — close each window to continue.\n")

    spotting.view()
    plt.title("Membership Function — Spotting")

    discoloration.view()
    plt.title("Membership Function — Discoloration")

    lesions.view()
    plt.title("Membership Function — Lesions")

    coating.view()
    plt.title("Membership Function — Coating")

    wilting.view()
    plt.title("Membership Function — Wilting")

    disease.view()
    plt.title("Membership Function — Disease Output Scale")

    plt.show()


def map_score_to_disease(score):
    """
    Given a crisp defuzzified score (0–100), return the name of the disease
    whose output MF has the highest membership at that score.

    This is more precise than simple range-checking: it correctly handles
    the overlap regions between adjacent triangular MFs.
    """
    best_name = "Undetermined"
    best_membership = 0.0

    for disease_name, membership_func in disease.terms.items():
        # Interpolate the MF value at the crisp score
        membership_value = np.interp(score, disease.universe, membership_func.mf)
        if membership_value > best_membership:
            best_membership = membership_value
            best_name = disease_name

    return best_name, best_membership


def run_diagnosis():
    """
    Main interactive diagnosis loop.

    Steps:
      1. Collect five symptom ratings from the user (0–10 each)
      2. Feed them into the Mamdani FIS
      3. Print the crisp diagnostic score and most likely disease
      4. Render the aggregated fuzzy output graph with the score marker
    """
    print("\n" + "=" * 52)
    print("  🌿  PLANT DOCTOR — Leaf Disease Diagnoser")
    print("=" * 52)
    print("Rate each symptom: 0 = absent, 10 = maximum severity.\n")

    # --- Collect inputs ---
    input_spotting      = get_validated_input("Spotting severity        (0–10): ")
    input_discoloration = get_validated_input("Discoloration severity   (0–10): ")
    input_lesions       = get_validated_input("Lesion severity          (0–10): ")
    input_coating       = get_validated_input("Coating severity         (0–10): ")
    input_wilting       = get_validated_input("Wilting severity         (0–10): ")

    # --- Feed into FIS ---
    diagnoser.input['spotting']      = input_spotting
    diagnoser.input['discoloration'] = input_discoloration
    diagnoser.input['lesions']       = input_lesions
    diagnoser.input['coating']       = input_coating
    diagnoser.input['wilting']       = input_wilting

    try:
        diagnoser.compute()
    except Exception as e:
        print(f"\n⚠  Inference error: {e}")
        print("   This usually means no rules fired. Try non-zero inputs.")
        return

    # --- Extract and interpret result ---
    score = diagnoser.output['disease']
    likely_disease, confidence = map_score_to_disease(score)

    # --- Print results ---
    print("\n" + "-" * 52)
    print(f"  Diagnostic Score : {score:.2f} / 100")
    print(f"  Most Likely      : {likely_disease}")
    print(f"  Confidence       : {confidence * 100:.1f}%")
    print("-" * 52)

    # --- Visualise the aggregated fuzzy output ---
    disease.view(sim=diagnoser)
    plt.title(f"Diagnosis Result: {likely_disease}  (score = {score:.2f})")
    plt.tight_layout()
    plt.show()


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == '__main__':
    # Show all MF plots first so the user understands the system, then diagnose
    visualize_membership_functions()
    run_diagnosis()
