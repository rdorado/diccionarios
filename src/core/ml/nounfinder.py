import sys
import numpy as np
import pickle

from sklearn.feature_selection import VarianceThreshold
from sklearn.naive_bayes import BernoulliNB

from bigrams import read_bigrams, read_tagged, make_noun_ft_array
from unigrams import read_unigrams

def help():
    print("Usage: python analysis.py <command>")
    print("List of commands:")
    print("  ")

def main():

    command = sys.argv[1]

    if command == "train":
        if len(sys.argv) != 4:
            sys.exit(1)

        input_file = sys.argv[2]
        bigrams = read_bigrams(input_file)

        tagged_file = sys.argv[3]
        data = read_tagged(tagged_file)

        target_labels = []
        target_arrays = []
        for label, words in data.items():
            for word in words:
                target_labels.append(label)    
                target_array = make_noun_ft_array(word, bigrams)
                target_arrays.append(target_array)

        X = np.array(target_arrays)
        Y = np.array(target_labels)

        clf = BernoulliNB()
        clf.fit(X, Y)

        # Save the trained model
        model_filename = sys.argv[4]
        with open(model_filename, 'wb') as model_file:
            pickle.dump(clf, model_file)

    elif command == "predict":

        model_file = sys.argv[2]
        bigrams_file = sys.argv[3]
        dict_file = sys.argv[4]
        threshold = int(sys.argv[5])

        clf = None
        with open(model_file, 'rb') as mf:
            clf = pickle.load(mf)

        if clf is None  :
            print("Error loading model.")
            sys.exit(1)
        else:
        
            bigrams = read_bigrams(bigrams_file)
            dic = read_unigrams(dict_file)
            for word, count in dic.items():
                if count < threshold:  
                    continue
                word_array = make_noun_ft_array(word, bigrams)
                prediction = clf.predict([word_array])
                if prediction[0] == "N":
                    print(word)

        """        
        ft_array = np.zeros(len(stopwords))
        cnt = 0
        target_arrays = []
        for target in targets:
            #print("********************************")
            #print("Target:", target, "\n")
            target_array = make_noun_ft_array(target, bigrams)
            print(target_array)
            target_arrays.append(target_array)
        
        X = np.array(target_arrays)
        print(X)
        sel = VarianceThreshold(threshold=(0.01))
        sel.fit_transform(X)
        print(sel.get_support(indices=True))
        """

        """
            for stopword, val in zip(stopwords, target_array):
                print(f"'{stopword}'\t{val}")
            ft_array = ft_array + target_array
            cnt = cnt + 1
        
        ft_array = ft_array / cnt

        print("================================")
        print("Averaged Feature Vector:")
        for stopword, val in zip(stopwords, ft_array):
            print(f"'{stopword}'\t{val}")
        print(ft_array)

        dic_file = sys.argv[3]
        dic = read_dictionary(dic_file)
        for word, count in dic.items():
            if count < 10:  
                continue
            word_array = make_noun_ft_array(word, bigrams)
            sim = np.dot(ft_array, word_array) #/ (np.linalg.norm(ft_array) * np.linalg.norm(word_array) + 1e-10)
            if sim > 0.2:
                print(f"'{word}'\t{sim}")
        """

if __name__ == "__main__":
    main()