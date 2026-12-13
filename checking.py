from sparseml import Parameter, Tensor

weights = Parameter([2.0, 1.1, -3.0])
weights.set_mask([False, False, True])

effective = weights.tensor()
inputs = Tensor([7.0, 3.0, 5.0])
output = (effective * inputs).sum()

print(output.data)  # -15.0

output.backward()
print(weights.grad)  # [0. 0. 5.]
