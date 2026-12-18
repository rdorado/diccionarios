import math
import sys
import os

import heapq

from preprocess import replace_punctuation, stopwords

def help():
    print("Usage: python unigrams.py <command>")
    print("List of commands:")
    print("  create <input_file> [output_file]")

def process_file(file_path):
    """
    Process a file and count word occurrences.
    
    Args:
        file_path: Path to the file to process
        
    Returns:
        Dictionary with words as keys and counts as values
    """
    word_count = {}
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                candidates = line.lower().split()
                for candidate in candidates:
                    # Remove punctuation if needed
                    
                    #translator = str.maketrans('', '', string.punctuation)
                    #word = word.translate(translator)
                    
                    #word = word.strip('.,¡!¿?;:-"\'()[]	_$1234567890%*&^#@`~«»•“”‘’')
                    clean_candidate = replace_punctuation(candidate)
                    tokens = clean_candidate.strip().split()
                    for word in tokens:
                        if word:
                            word_count[word] = word_count.get(word, 0) + 1
    except Exception as e:
        print(f"Error processing file {file_path}: {e}")
        return {}
    
    return word_count

def read_unigrams(file_path):
    """
    Read a dictionary file and return a word count dictionary.
    
    Args:
        file_path: Path to the dictionary file
    Returns:
        Dictionary with words as keys and counts as values
    """
    word_count = {}
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) == 2:
                word, count = parts
                word_count[word] = int(count)
                
    
    return word_count

def write_unigrams(file_path, unigrams, threshold=0):
    with open(file_path, 'w', encoding='utf-8') as out_f:
        for word, count in sorted(unigrams.items()):
            if count >= threshold:
                out_f.write(f"{word}\t{count}\n")

def print_filtered(dictionary, minthreshold, maxthreshold, skip_stopwords=False):
    for word, count in dictionary.items():
        if skip_stopwords and word in stopwords:
            continue
        if count >= minthreshold and count <= maxthreshold:
            print(f"'{word}'\t{count}")

def calculate_N(dictionary):
    """
    Calculate the total count of words in the dictionary.
    
    Args:
        dictionary: Dictionary with words as keys and counts as values
        
    Returns:
        Total count of words
    """
    total = sum(dictionary.values())
    return total

def main():

    if len(sys.argv) < 2:

        sys.exit(1)

    command = sys.argv[1]

    if command == "create":
        if len(sys.argv) < 5:
            print("Usage: python makedict.py create <input_files> <output_file> threshold")
            sys.exit(1)

        input_file = sys.argv[2]
        result = None
        if not os.path.exists(input_file):
            print(f"File {input_file} does not exist. Skipping.")
        else:
            print(f"Processing input file: {input_file}")
            result = process_file(input_file)

        output_file = sys.argv[-2]
        threshold = int(sys.argv[-1])
        if result is not None:
            try:
                write_unigrams(output_file, result, threshold)
                print(f"Dictionary written to {output_file}")
            except Exception as e:
                print(f"Error writing to output file {output_file}: {e}")

        print(f"Input file: {input_file}")
        print(f"Output file: {output_file}")

    elif command == "create-batch":
        if len(sys.argv) < 5:
            print("Usage: python makedict.py create-batch <input_directory> <output_file> threshold")
            sys.exit(1)

        input_directory = sys.argv[2]
        output_directory = sys.argv[3]
        threshold = int(sys.argv[-1])

        if not os.path.isdir(input_directory):
            print("Error. Provided input directory does not exist. Exiting.")
            sys.exit(1)

        if not os.path.isdir(output_directory):
            print("Error. Provided output directory does not exist. Exiting.")
            sys.exit(1)

        for f in os.listdir(input_directory):
            input_file = os.path.join(input_directory, f)
            result = None
            if os.path.isfile(input_file):
                print(f"Processing input file: {input_file}")
                result = process_file(input_file)

            if result is not None:
                output_file = os.path.join(output_directory, f"{os.path.splitext(os.path.basename(input_file))[0]}.unigrams")
                try:
                    write_unigrams(output_file, result, threshold)

                    print(f"Input file: {input_file}")
                    print(f"Dictionary written to {output_file}")
                except Exception as e:
                    print(f"Error writing to output file {output_file}: {e}")

    elif command == "merge-batch":
        if len(sys.argv) < 5:
            print("Usage: python makedict.py merge-batch <input_directory> <output_file> threshold")
            sys.exit(1)

        input_directory = sys.argv[2]
        output_file = sys.argv[3]
        threshold = int(sys.argv[4])
        merged_dict = {}

        if not os.path.isdir(input_directory):
            print("Error. Provided input directory does not exist. Exiting.")
            sys.exit(1)

        output_dir = os.path.dirname(output_file)
        if not os.path.isdir(output_dir):
            print("Error. Parent directory of output file does not exist. Exiting.")
            sys.exit(1)

        for f in os.listdir(input_directory):
            dict_file = os.path.join(input_directory, f)
            if os.path.isfile(dict_file):
                try:
                    dictionary = read_unigrams(dict_file)
                    for word, count in dictionary.items():
                        merged_dict[word] = merged_dict.get(word, 0) + int(count)
                except Exception as e:
                    print(f"Error reading dictionary file {dict_file}: {e}")

            try:
                with open(output_file, 'w', encoding='utf-8') as out_f:
                    for word, count in sorted(merged_dict.items()):
                        if count >= threshold:
                            out_f.write(f"{word}\t{count}\n")
                print(f"Merged dictionary {dict_file} written to {output_file}")
            except Exception as e:
                print(f"Error writing to output file {output_file}: {e}")

    elif command == "compare":
        if len(sys.argv) < 4:
            print("Usage: python makedict.py compare <dict_file1> <dict_file2>")
            sys.exit(1)

        dict_file1 = sys.argv[2]
        dict_file2 = sys.argv[3]

        dict1 = read_unigrams(dict_file1)
        dict2 = read_unigrams(dict_file2)

        dic1N = calculate_N(dict1)
        dic2N = calculate_N(dict2)

        word_in_common = set(dict1.keys()) & set(dict2.keys())

        result = 0
        for word in sorted(word_in_common):
            result = result + min(dict1[word]/dic1N, dict2[word]/dic2N)

        print(f"Result: {result}")

    elif command == "filter":
        if len(sys.argv) != 5:
            sys.exit(1)

        input_file = sys.argv[2]
        dic = read_unigrams(input_file)

        minthreshold = int(sys.argv[3])
        maxthreshold = int(sys.argv[4])
        print_filtered(dic, minthreshold=minthreshold, maxthreshold=maxthreshold, skip_stopwords=True)

    elif command == "calculate-tfidf":
        if len(sys.argv) != 3:
            print("Usage: python unigrams.py calculate-tfidf <dict_file> <total_documents>")
            sys.exit(1)

        dict_file = sys.argv[2]
        

        def compute_tf(doc):
            """TF: Count of word / total words in document."""
            tf_dict = {}
            doc_len = len(doc)
            for word in doc:
                tf_dict[word] = tf_dict.get(word, 0) + 1
            # Normalize by document length
            for word in tf_dict:
                tf_dict[word] = tf_dict[word] / float(doc_len)
            return tf_dict

        def compute_idf(all_docs, vocabulary):
            """IDF: log(Total Documents / Documents with word)."""
            idf_dict = {}
            N = len(all_docs)
            
            # Count how many documents contain each word
            for word in vocabulary:
                num_docs_with_word = sum(1 for doc in all_docs if word in doc)
                # Using smoothing (+1) to avoid division by zero errors
                idf_dict[word] = math.log((N + 1) / (float(num_docs_with_word) + 1)) + 1
            return idf_dict

        maxdoc = 10
        currdoc = 0
        currdocid = 0
        docs = []
        vocabulary = []
        with open(dict_file, 'r', encoding='utf-8') as f:
            dic = {}
            for line in f:
                words = line.strip().split(' ')
                if len(words) < 10: continue
                
                if currdoc == 0:
                    docs.append(words)
                    currdocid = len(docs) - 1
                else:
                    docs[currdocid].extend(words)
                
                currdoc += 1

                if currdoc == maxdoc:
                    currdoc = 0

                for w in words:
                    if w not in vocabulary:
                        vocabulary.append(w)
        print(docs)
        idfs = compute_idf(docs, vocabulary)

        tfidf_matrix = []

        for doc in docs:
            tf = compute_tf(doc)
            # Map the TF-IDF scores back to the fixed vocabulary order
            tfidf_vector = [tf.get(word, 0) * idfs[word] for word in vocabulary]
            tfidf_matrix.append(tfidf_vector)


        print(f"Vocabulary: {vocabulary}, Length: {len(vocabulary)}\n")
        for i, vector in enumerate(tfidf_matrix):
            #for val in vector:

            doc_wrds_indices = set([vocabulary.index(wrd) for wrd in docs[i]])
            indexed_list = [(indx, vector[indx]) for indx in doc_wrds_indices]
            sorted_pairs = sorted(indexed_list, key=lambda x: x[1])
            #print(sorted_pairs)
            sorted_pairs = [pair for pair in sorted_pairs if pair[1] > 0]
            #print(sorted_pairs)
            # Extract the indices from the first N pairs
            top_n_indices = [pair[0] for pair in sorted_pairs[-20:]]

            for indx in top_n_indices:
                
                print(f"Doc {i+1} Word '{vocabulary[indx]}' TF-IDF: {round(vector[indx], 4)}")
            #print(f"Doc {i+1} TF-IDF: {[round(val, 4) for val in vector]}")

        print("Number of documents:", len(docs))
    else:
        print(f"Unknown command: {command}")
        help()
        sys.exit(1)

if __name__ == "__main__":
    main()