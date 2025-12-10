from flask import Flask, render_template, request, jsonify
import numpy as np
import json

from estimators import wigner_pdf, gg_pdf, empirical_pdf, ratio_empirical_pdf, ratio_surmise_pdf, local_normalize, mle
from math_functions import generate_spacings

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/generate_spacings', methods=['POST'])
def generate_spacings_request():
    data = request.json
    n = int(data.get('n', 100))
    beta = float(data.get('beta', 1))
    
    spacings = generate_spacings(beta, n).tolist()
    
    return jsonify({
        'spacings': spacings,
        'count': len(spacings)
    })

@app.route('/estimate_beta', methods=['POST'])
def estimate_beta():
    data = request.json
    spacings_str = data.get('spacings', '')
    
    # Parse spacings
    try:
        spacings = [float(x.strip()) for x in spacings_str.replace(',', ' ').split() if x.strip()]
    except ValueError:
        return jsonify({'error': 'Invalid spacing data. Please enter numbers separated by spaces or commas.'}), 400
    
    if len(spacings) == 0:
        return jsonify({'error': 'No spacings provided.'}), 400
    
    # Estimate beta using all three methods
    normalized_spacings, ratios, beta_hats = mle(spacings, pdfs=[wigner_pdf, gg_pdf, empirical_pdf, ratio_surmise_pdf, ratio_empirical_pdf])
    beta_wigner, beta_gg, beta_empirical, beta_ratio_surmise, beta_ratio_empirical = beta_hats
    ratios = ratios[ratios<=5]

    # Generate histogram data
    hist, bin_edges = np.histogram(normalized_spacings, bins=30, density=True)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    ratio_hist, ratio_bin_edges = np.histogram(ratios, bins=30, density=True)
    ratio_bin_centers = (ratio_bin_edges[:-1] + ratio_bin_edges[1:]) / 2
    
    # Generate curves for each estimate
    s_range = np.linspace(0, max(normalized_spacings) * 1.2, 200)
    r_range = np.linspace(0, max(ratios) * 1.2, 200)

    wigner_curve = wigner_pdf(s_range, beta_wigner)
    gg_curve = gg_pdf(s_range, beta_gg)
    empirical_curve = empirical_pdf(s_range, beta_empirical)

    ratio_surmise_curve = ratio_surmise_pdf(r_range, beta_ratio_surmise)
    ratio_empirical_curve = ratio_empirical_pdf(r_range, beta_ratio_empirical)

    return jsonify({
        'beta_estimates': {
            'wigner': beta_wigner,
            'gg': beta_gg,
            'empirical': beta_empirical,
            'ratio_surmise': beta_ratio_surmise,
            'ratio_empirical': beta_ratio_empirical
        },
        'histogram': {
            'x': bin_centers.tolist(),
            'y': hist.tolist()
        },
        'ratio_histogram': {
            'x': ratio_bin_centers.tolist(),
            'y': ratio_hist.tolist()
        },
        'curves': {
            'wigner': {
                'x': s_range.tolist(),
                'y': wigner_curve.tolist()
            },
            'gg': {
                'x': s_range.tolist(),
                'y': gg_curve.tolist()
            },
            'empirical': {
                'x': s_range.tolist(),
                'y': empirical_curve.tolist()
            },
            'ratio_surmise': {
                'x': r_range.tolist(),
                'y': ratio_surmise_curve.tolist()
            },
            'ratio_empirical': {
                'x': r_range.tolist(),
                'y': ratio_empirical_curve.tolist()
            }
        },
        'spacing_count': len(spacings)
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)