import numpy as np
import pandas
import scipy

gamma = lambda x: scipy.special.gamma(x)

# load files with empirical data
spacings_df = pandas.read_csv('empirical_spacings.csv')
probabilities_df = pandas.read_csv('empirical_probabilities.csv')

ratio_normalizations_df = pandas.read_csv('ratio_normalizations.csv')
ratio_probabilities_df = pandas.read_csv('ratio_probabilities.csv')
ratio_normalizations_dict = dict(zip(ratio_normalizations_df['beta'], ratio_normalizations_df['Z']))

# various probability distribution functions
def wigner_pdf(spacings, beta):
    a = 2*(gamma((beta+2)/2))**(beta+1)/(gamma((beta+1)/2))**(beta + 2)
    b = (gamma((beta+2)/2))**2/(gamma((beta+1)/2))**2
    
    return a*(spacings**beta)*np.exp(-b*spacings**2)

def gg_pdf(spacings, beta):
    w1 = beta
    w2 = 2-np.exp(-2.12*beta**0.75)
    a = w2*gamma((2+w1)/w2)**(w1+1)/gamma((1+w1)/w2)**(w1+2)
    b = (gamma((2+w1)/w2)/gamma((1+w1)/w2))**w2
    
    return a*spacings**w1*np.exp(-b*spacings**w2)

def empirical_pdf(spacings, beta):
    rounded_spacings = np.round(spacings*1000)
    rounded_spacings = np.clip(rounded_spacings, 0, 9999)
    beta_probabilities = probabilities_df[f"pdf_{beta:.1f}"]

    return beta_probabilities.iloc[rounded_spacings]

def empirical_pdf_v2(spacings, beta):
    beta_spacings = spacings_df[f"pdf_{beta:.1f}"]
    kde = scipy.stats.gaussian_kde(beta_spacings)

    return kde(spacings)

def ratio_surmise_pdf(ratios, beta):
    return 1/ratio_normalizations_dict[beta]*(ratios+ratios**2)**beta/(ratios**2+ratios+1)**(1+1.5*beta)

def ratio_empirical_pdf(ratios, beta):
    rounded_ratios = np.round(ratios*1000)
    rounded_ratios = np.clip(rounded_ratios, 0, 9999)
    beta_ratio_probabilities = ratio_probabilities_df[f'ratio_pdf_{beta:.1f}']

    return beta_ratio_probabilities.iloc[rounded_ratios]

# code for maximum likelihood estimator
def local_normalize(spacings, window_size=31):
    normalized_spacings = np.zeros_like(spacings)
    half_window = window_size // 2

    for i in range(len(spacings)):
        start = max(0, i - half_window)
        end = min(len(spacings), i + half_window + 1)
        local_mean = np.mean(spacings[start:end])
        normalized_spacings[i] = spacings[i] / local_mean

    return normalized_spacings

def mle(spacings, pdfs=[wigner_pdf, gg_pdf, empirical_pdf, ratio_surmise_pdf, ratio_empirical_pdf], \
        ratio_based=[ratio_surmise_pdf, ratio_empirical_pdf], local_normalization=True, window_size=31, remove=0.1):
    k = len(pdfs)

    if local_normalization:
        normalized_spacings = local_normalize(spacings, window_size=window_size)
    else:
        normalized_spacings = np.array(spacings)/np.mean(spacings)

    n = len(normalized_spacings)
    normalized_spacings = normalized_spacings[round(n*remove):-1-round(n*remove)]

    ratios = np.array(spacings[round(n*remove):-1-round(n*remove)])
    ratios = ratios[1:]/ratios[:-1]

    max_log_likelihoods = [-np.inf]*k
    best_betas = [None]*k

    for i in range(k):
        for beta in np.round(np.arange(0.1, 10, 0.1), 1):
            if pdfs[i] in ratio_based:
                log_likelihood = np.sum(np.log(pdfs[i](ratios[ratios<10], beta)))
            else:
                log_likelihood = np.sum(np.log(pdfs[i](normalized_spacings, beta)))
            if log_likelihood > max_log_likelihoods[i]:
                max_log_likelihoods[i] = log_likelihood
                best_betas[i] = round(beta, 1)

    return normalized_spacings, ratios, best_betas