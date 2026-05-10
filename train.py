import linear_regression

def main():
    raw_labelled_data = [
        "24,Software Engineer,7300",
        "26,High School Teacher,6100",
        "27,Dentist,12700",
        "43,Dentist,17500",
        "31,Accountant,7400",
        "25,Dentist,11600",
        "52,Software Engineer,17200",
        "56,Dentist,20400",
        "25,Software Engineer,10100",
        "46,Accountant,12400"
    ]
    labelled_dataset = linear_regression.dataset_formatter(raw_labelled_data)
    model = linear_regression.LinearRegression(3)

    print(f"Initial loss: {model.compute_loss(labelled_dataset)}")

    total_updates = 10000
    learning_rate = 0.00013
    
    # loop to do desired # of updates to our model
    for i in range(total_updates):
        model.update(learning_rate,labelled_dataset)
        print(f"Update{i+1} Loss:{model.compute_loss(labelled_dataset)}")
    
    print(f"Trained parameters: {model.parameters}")

    print({model.predict(input_feature_vector=[1,43,2])})

if __name__ == "__main__":
    main()