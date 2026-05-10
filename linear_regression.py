# creates a Linear Regression model object.
class LinearRegression:

    def __init__(self, size):

        self.size = size
        self.parameters = []

        for _ in range(size):
            self.parameters.append(0)
    
    # predict the label for the given input
    def predict(self, input_feature_vector):
        model_output = 0

        for i in range(len(self.parameters)):
            model_output = model_output + self.parameters[i] * input_feature_vector[i]

        return model_output
    
    # computes the loss of the model on the dataset
    def compute_loss(self, dataset):

        model_loss = 0

        for i in range(len(dataset)):

            model_prediction = self.predict(input_feature_vector=dataset[i]["feature_vector"])
            label = dataset[i]["label"]
            loss_contribution = pow((model_prediction - label), 2)
            model_loss += loss_contribution

        return (model_loss) / 2
    
    # does one complete update to the model's parameters with batch gradient descent
    def update(self, learning_rate, training_set):
        for j in range(self.size):

            # compute the update term for jth parameter
            jth_update_term = 0
            for i in range(len(training_set)):
                ith_example  = training_set[i]
                jth_update_term += (learning_rate) * (ith_example["feature_vector"][j]) * (self.predict(input_feature_vector=ith_example["feature_vector"]) - ith_example["label"])

            # updating jth parameter
            self.parameters[j] = self.parameters[j] - jth_update_term


# maps each job to a unique integer
def map_job(job):

    possible_jobs = ["Accountant","Dentist","High School Teacher","Software Engineer"]

    for i in range(len(possible_jobs)):
        if job == possible_jobs[i]:
            return i


# transforms the raw data and stores it in a prediefined structure.
def dataset_formatter(raw_data: list):
    formatted_dataset = []

    for data_point in raw_data:
        age, job, salary = data_point.split(",")
        job_mapped = map_job(job)

        data_point_formatted = {"feature_vector":[1, int(age), job_mapped],
                   "label":int(salary)
                    }
        
        formatted_dataset.append(data_point_formatted)
    
    return formatted_dataset

def main():
    print("This is a library. It provides you tools to implement the Linear regression algorithm!")

if __name__ == "__main__":
    main()





