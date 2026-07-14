import os
import numpy as np
import scipy.io
import matplotlib.pyplot as plt
import matplotlib as mpl
import tensorflow as tf
from tensorflow.keras import models
from tensorflow.keras import layers
from sklearn.preprocessing import MinMaxScaler
    
# Loads the OTGO forces & torques for the given axis
def load_data(axis, N):
    current_directory = os.getcwd()
    file_names = os.listdir(current_directory)
    directory = [file for file in file_names if file.startswith('FT' + axis + str(N))]
    
    mat_content = scipy.io.loadmat(directory[0])      
    output = mat_content['forces_torquesx']
    output = np.transpose(output)
    
    return output

def plot_single_comparison(ref_input, pred_output, original_output, ft_type, axis):

    plt.figure(figsize=(8, 6))
    plt.plot(ref_input, pred_output, label='Predicted Output', color='blue')
    plt.plot(ref_input, original_output, label='Original Output', color='red')
    plt.xlabel('{} coordinates ($\mu$m)'.format(axis))
    if ft_type == 'F':
        plt.ylabel('Forces (pN) in {}'.format(axis))
    elif ft_type == 'T':
        plt.ylabel('Torques $\times 10^{{-20}}$N in {}'.format(axis))
        
    plt.title('Predicted vs. Original Output')
    plt.legend()
    plt.grid(True)
    plt.show()
    

def plot_multiple_comparison(ref_input, pred_output, original_output, ft_type, axis):

    plt.figure(figsize=(8, 6))
    
    if pred_output.shape[1] == 3 and ft_type == 'F':
        plt.plot(ref_input, pred_output[:,0], label='Predicted Fx', color='blue')
        plt.plot(ref_input, pred_output[:,1], label='Predicted Fy', color='red')
        plt.plot(ref_input, pred_output[:,2], label='Predicted Fz', color='green')
        plt.plot(ref_input, original_output[:,0], label='Original Fx', linestyle='--', alpha=0.7, color='blue')
        plt.plot(ref_input, original_output[:,1], label='Original Fy', linestyle='--', alpha=0.7, color='red')
        plt.plot(ref_input, original_output[:,2], label='Original Fz', linestyle='--', alpha=0.7, color='green')
        
    elif pred_output.shape[1] == 3 and ft_type == 'T':
        plt.plot(ref_input, pred_output[:,0], label='Predicted Tx', color='blue')
        plt.plot(ref_input, pred_output[:,1], label='Predicted Ty', color='red')
        plt.plot(ref_input, pred_output[:,2], label='Predicted Tz', color='green')
        plt.plot(ref_input, original_output[:,0], label='Original Tx', linestyle='--', alpha=0.7, color='blue')
        plt.plot(ref_input, original_output[:,1], label='Original Ty', linestyle='--', alpha=0.7, color='red')
        plt.plot(ref_input, original_output[:,2], label='Original Tz', linestyle='--', alpha=0.7, color='green')
    
    elif pred_output.shape[1] == 6 and ft_type == 'both':
        plt.plot(ref_input[:,0], pred_output[:,0], label='Predicted Fx', color='blue')
        plt.plot(ref_input[:,0], pred_output[:,1], label='Predicted Fy', color='red')
        plt.plot(ref_input[:,0], pred_output[:,2], label='Predicted Fz', color='green')
        plt.plot(ref_input[:,0], pred_output[:,3], label='Predicted Tx', color='cyan')
        plt.plot(ref_input[:,0], pred_output[:,4], label='Predicted Ty', color='magenta')
        plt.plot(ref_input[:,0], pred_output[:,5], label='Predicted Tz', color='yellow')
        plt.plot(ref_input[:,0], original_output[:,0], label='Original Fx', linestyle='--', alpha=0.7, color='blue')
        plt.plot(ref_input[:,0], original_output[:,1], label='Original Fy', linestyle='--', alpha=0.7, color='red')
        plt.plot(ref_input[:,0], original_output[:,2], label='Original Fz', linestyle='--', alpha=0.7, color='green')
        plt.plot(ref_input[:,0], original_output[:,3], label='Original Tx', linestyle='--', alpha=0.7, color='cyan')
        plt.plot(ref_input[:,0], original_output[:,4], label='Original Ty', linestyle='--', alpha=0.7, color='magenta')
        plt.plot(ref_input[:,0], original_output[:,5], label='Original Tz', linestyle='--', alpha=0.7, color='yellow')
        
    plt.xlabel('{} coordinates ($\mu$m)'.format(axis))
    if ft_type == 'F':
        plt.ylabel('Forces (pN)')
    elif ft_type == 'T':
        plt.ylabel('Torques ($\times 10^{{-20}}$N)')
        
    plt.title('Predicted vs. Original Output')
    plt.legend()
    plt.grid(True)
    plt.show()

def normalize(inp):
    scaler = MinMaxScaler()
    return scaler.fit_transform(inp)

def train_data(num_hidden_layers, hiddenlayer, actfun, num_epoch, input_train, output_train, i_size, o_size, input_val=None, output_val=None):
    model = models.Sequential()
    model.add(layers.Dense(hiddenlayer, activation=actfun, input_shape=(i_size,)))
    
    for _ in range(num_hidden_layers - 1):  # Add additional hidden layers
        model.add(layers.Dense(hiddenlayer, activation=actfun))
    
    model.add(layers.Dense(o_size, activation='linear'))
    
    model.compile(optimizer='adam', loss='mse', metrics=['accuracy'])
    
    loss = []
    acc = []
    
    if input_val is not None and output_val is not None:
        val_loss = []
        history = model.fit(input_train, output_train, epochs = num_epoch, 
                        validation_data = (input_val,output_val),
                        shuffle = True, verbose = 0);
        val_loss.extend(history.history['val_loss'])
    else:
        history = model.fit(input_train, output_train, epochs = num_epoch, 
                        shuffle = True, verbose = 0);
        
    loss.extend(history.history['loss'])
    acc.extend(history.history['accuracy'])
    
    if input_val is None:
        return model, loss, acc
    else:
        return model, loss, val_loss, acc

# Plot losses
def plot_losses(loss,val_loss=None):
    
    plt.figure()
    plt.plot(loss, label = 'Training');
    if val_loss != None:
        plt.plot(val_loss, label = 'Validation');
        
    plt.xlabel('Epoch');
    plt.ylabel('Losses');
    plt.legend();

# Train a NN on a Random Grid of size N (needs at least N amount of pre calculated data)
# If None, uses all the data available
def RG_training(num_hidden_layers, hiddenlayer, actfun, num_epoch, i_size, o_size, per=None, N=None):
    prefix = 'RG(40X40)1mW_i5_o6'
    current_directory = os.getcwd()
    file_names = os.listdir(current_directory)
    matching_files = [file for file in file_names if file.startswith(prefix)]
    matching_files = sorted(matching_files)
    
    if N is None:
        N = len(matching_files) * 10000
    else:
        if N > len(matching_files) * 10000:
            raise ValueError("There are not enough data points!")
        
    data = np.zeros([N,12])
    
    for i in range(int(N/10000)):
        mat_contents = scipy.io.loadmat(prefix + '({})'.format(str(i+1)))
        x = mat_contents['x']
        y = mat_contents['y']
        z = mat_contents['z']
        angle1 = mat_contents['angle1']
        angle2 = mat_contents['angle2']
        output = mat_contents['output']
        
        data[0:(i+1)*10000,0] = x[:,0]*1e+6
        data[0:(i+1)*10000,1] = y[:,0]*1e+6
        data[0:(i+1)*10000,2] = z[:,0]*1e+6
        data[0:(i+1)*10000,3] = np.cos(angle2[:,0])
        data[0:(i+1)*10000,4] = np.sin(angle2[:,0])
        data[0:(i+1)*10000,5] = angle1[:,0]
        data[0:(i+1)*10000,6] = output[0,:] * 1e+12
        data[0:(i+1)*10000,7] = output[1,:] * 1e+12
        data[0:(i+1)*10000,8] = output[2,:] * 1e+12
        data[0:(i+1)*10000,9] = output[3,:] * 1e+20
        data[0:(i+1)*10000,10] = output[4,:] * 1e+20
        data[0:(i+1)*10000,11] = output[5,:] * 1e+20
        
    mat_contents = scipy.io.loadmat(prefix + '({})'.format(str(int(N/10000))))
    x = mat_contents['x']
    y = mat_contents['y']
    z = mat_contents['z']
    angle1 = mat_contents['angle1']
    angle2 = mat_contents['angle2']
    output = mat_contents['output']

    if np.mod(N,10000) != 0:
        data[int(N/10000)*10000:int(N/10000)*10000+np.mod(N,10000),0] = x[0:np.mod(N,10000)]*1e+6
        data[int(N/10000)*10000:int(N/10000)*10000+np.mod(N,10000),1] = y[0:np.mod(N,10000)]*1e+6
        data[int(N/10000)*10000:int(N/10000)*10000+np.mod(N,10000),2] = z[0:np.mod(N,10000)]*1e+6
        data[int(N/10000)*10000:int(N/10000)*10000+np.mod(N,10000),3] = np.cos(angle2[0:np.mod(N,10000)])
        data[int(N/10000)*10000:int(N/10000)*10000+np.mod(N,10000),4] = np.sin(angle2[0:np.mod(N,10000)])
        data[int(N/10000)*10000:int(N/10000)*10000+np.mod(N,10000),5] = angle1[0:np.mod(N,10000)]
        data[int(N/10000)*10000:int(N/10000)*10000+np.mod(N,10000),6] = output[0,0:np.mod(N,10000)].reshape(-1, 1) * 1e+12
        data[int(N/10000)*10000:int(N/10000)*10000+np.mod(N,10000),7] = output[1,0:np.mod(N,10000)].reshape(-1, 1) * 1e+12
        data[int(N/10000)*10000:int(N/10000)*10000+np.mod(N,10000),8] = output[2,0:np.mod(N,10000)].reshape(-1, 1) * 1e+12
        data[int(N/10000)*10000:int(N/10000)*10000+np.mod(N,10000),9] = output[3,0:np.mod(N,10000)].reshape(-1, 1) * 1e+20
        data[int(N/10000)*10000:int(N/10000)*10000+np.mod(N,10000),10] = output[4,0:np.mod(N,10000)].reshape(-1, 1) * 1e+20
        data[int(N/10000)*10000:int(N/10000)*10000+np.mod(N,10000),11] = output[5,0:np.mod(N,10000)].reshape(-1, 1) * 1e+20
    
    if per is None:
        input_train = data[:,0:i_size]
        output_train = data[:,6:6+o_size]
        
        NN_variables =  train_data(num_hidden_layers, hiddenlayer, actfun, num_epoch, input_train, output_train, i_size, o_size), data
        return (*NN_variables, data)
    else:
        ntot = len(data[:,0])
        ntrain = int(ntot*per)
        
        input_train = data[0:ntrain,0:i_size]
        output_train = data[0:ntrain,6:6+o_size]
        input_validation = data[ntrain:ntot,0:i_size]
        output_validation = data[ntrain:ntot,6:6+o_size]
    
        NN_variables = train_data(num_hidden_layers, hiddenlayer, actfun, num_epoch, input_train, output_train, i_size, o_size, input_validation, output_validation)
        return (*NN_variables, data)
    
num_hidden_layers = 3
hiddenlayer = 64
actfun = 'tanh' 
num_epoch = 100;

fname_training_RD = 'RD1.mat'; # NA = 1.3, p = 1mw

# Example trainings (Linear Grid, without validation)
fname_training_LG = 'LG1.mat'; # NA = 1.3, p = 1mw

mat_contents = scipy.io.loadmat(fname_training_LG)

xi = mat_contents['xi']
yi = mat_contents['yi']
zi = mat_contents['zi']
FX = mat_contents['FX']
FY = mat_contents['FY']
FZ = mat_contents['FZ']
TX = mat_contents['TX']
TY = mat_contents['TY']
TZ = mat_contents['TZ']

# 1 input 1 output (x; Fx)
data = np.c_[xi[:,0]*1e+6, FX[:,0]*1e+12]
input_train = data[:,0]
output_train = data[:,1]

model, loss, acc = train_data(num_hidden_layers, hiddenlayer, 
                            actfun, num_epoch, 
                            input_train, output_train,1,1) 

ref_input = np.linspace(-3, 3, 600).reshape(-1, 1)
pred_output = model.predict(ref_input)

plot_single_comparison(ref_input, pred_output, FX[:,0]*1e+12, 'F', 'X')
plot_losses(loss)

# 1 input 3 output (x; Fx, Fy, Fz)
data = np.c_[xi[:,0]*1e+6, FX[:,0]*1e+12, FX[:,1]*1e+12, FX[:,2]*1e+12]
input_train = data[:,0]
output_train = data[:,1:4]

model, loss, acc = train_data(num_hidden_layers, hiddenlayer, 
                            actfun, num_epoch, 
                            input_train, output_train,1,3) 

ref_input = np.linspace(-3, 3, 600).reshape(-1, 1)
pred_output = model.predict(ref_input)

plot_multiple_comparison(ref_input, pred_output, FX*1e+12, 'F','X')
plot_losses(loss)

# 1 input 3 output (y; Fx, Fy, Fz)
data = np.c_[yi[:,0]*1e+6, FY[:,0]*1e+12, FY[:,1]*1e+12, FY[:,2]*1e+12]
input_train = data[:,0]
output_train = data[:,1:4]

model, loss, acc = train_data(num_hidden_layers, hiddenlayer, 
                            actfun, num_epoch, 
                            input_train, output_train,1,3) 

ref_input = np.linspace(-1, 1, 200).reshape(-1, 1)
pred_output = model.predict(ref_input)

plot_multiple_comparison(ref_input, pred_output, FY*1e+12, 'F','Y')
plot_losses(loss)

# 1 input 3 output (z; Fx, Fy, Fz)
data = np.c_[zi[:,0]*1e+6, FZ[:,0]*1e+12, FZ[:,1]*1e+12, FZ[:,2]*1e+12]
input_train = data[:,0]
output_train = data[:,1:4]

model, loss, acc = train_data(num_hidden_layers, hiddenlayer, 
                            actfun, num_epoch, 
                            input_train, output_train,1,3) 

ref_input = np.linspace(-2, 2, 400).reshape(-1, 1)
pred_output = model.predict(ref_input)

plot_multiple_comparison(ref_input, pred_output, FZ*1e+12, 'F', 'Z')
plot_losses(loss)



# Example Training (Random Grid, with validation)
# 1 input 3 output (x; Fx, Fy, Fz)
shuffled_indices = np.random.permutation(len(xi))
shuffled_x = xi[shuffled_indices]
shuffled_FX = FX[shuffled_indices]

data = np.c_[shuffled_x[:,0]*1e+6, shuffled_FX[:,0]*1e+12, shuffled_FX[:,1]*1e+12, shuffled_FX[:,2]*1e+12]

per = 0.9
ntot = len(data[:,0])
ntrain = int(ntot*per)

input_train = data[0:ntrain,0]
output_train = data[0:ntrain,1:4]
input_validation = data[ntrain:ntot,0]
output_validation = data[ntrain:ntot,1:4]

model, loss, val_loss, acc = train_data(num_hidden_layers, hiddenlayer, 
                                        actfun, num_epoch, 
                                        input_train, output_train, 
                                        1, 3, input_validation, output_validation)

ref_input = np.linspace(-3, 3, 600).reshape(-1, 1)
pred_output = model.predict(ref_input)

plot_multiple_comparison(ref_input, pred_output, FX*1e+12, 'F','X')
plot_losses(loss, val_loss)


# 1 input 3 output (y; Fx, Fy, Fz)
shuffled_indices = np.random.permutation(len(yi))
shuffled_y = yi[shuffled_indices]
shuffled_FY = FY[shuffled_indices]

data = np.c_[shuffled_y[:,0]*1e+6, shuffled_FY[:,0]*1e+12, shuffled_FY[:,1]*1e+12, shuffled_FY[:,2]*1e+12]

per = 0.9
ntot = len(data[:,0])
ntrain = int(ntot*per)

input_train = data[0:ntrain,0]
output_train = data[0:ntrain,1:4]
input_validation = data[ntrain:ntot,0]
output_validation = data[ntrain:ntot,1:4]

model, loss, val_loss, acc = train_data(num_hidden_layers, hiddenlayer, 
                                        actfun, num_epoch,
                                        input_train, output_train, 
                                        1, 3, input_validation, output_validation, )

ref_input = np.linspace(-1, 1, 200).reshape(-1, 1)
pred_output = model.predict(ref_input)

plot_multiple_comparison(ref_input, pred_output, FY*1e+12, 'F','Y')
plot_losses(loss, val_loss)


# 1 input 3 output (z; Fx, Fy, Fz) 
shuffled_indices = np.random.permutation(len(zi))
shuffled_z = zi[shuffled_indices]
shuffled_FZ = FZ[shuffled_indices]

data = np.c_[shuffled_z[:,0]*1e+6, shuffled_FZ[:,0]*1e+12, shuffled_FZ[:,1]*1e+12, shuffled_FZ[:,2]*1e+12]

per = 0.9
ntot = len(data[:,0])
ntrain = int(ntot*per)

input_train = data[0:ntrain,0]
output_train = data[0:ntrain,1:4]
input_validation = data[ntrain:ntot,0]
output_validation = data[ntrain:ntot,1:4]

model, loss, val_loss, acc = train_data(num_hidden_layers, hiddenlayer, 
                                        actfun, num_epoch, 
                                        input_train, output_train, 
                                        1, 3, input_validation, output_validation)

ref_input = np.linspace(-2, 2, 400).reshape(-1, 1)
pred_output = model.predict(ref_input)

plot_multiple_comparison(ref_input, pred_output, FZ*1e+12, 'F', 'Z'  )
plot_losses(loss,val_loss)

# Save the model to the current directory
model.save('my_model.h5')

# Load a model from the current directory
# model = models.load_model('my_model.h5')

model, loss, val_loss, acc, data = RG_training(num_hidden_layers, hiddenlayer, actfun, num_epoch, 6, 6, per=0.9, N=10000)

N = 600 # Size of reference grid
original_data = load_data('X',N) 

x_ref = np.linspace(-3, 3, N).reshape(-1, 1)
y_ref = np.zeros(N).reshape(-1,1)
z_ref = np.zeros(N).reshape(-1,1)
ang1_ref = np.zeros(N).reshape(-1,1)
ang2_ref = np.zeros(N).reshape(-1,1)

ref_input = np.c_[x_ref, y_ref, z_ref, np.cos(ang2_ref), np.sin(ang2_ref), ang1_ref]
pred_output = model.predict(ref_input)

plot_multiple_comparison(ref_input, pred_output, original_data, 'both', 'X')
plot_losses(loss,val_loss)


# 28.09.2023 
data = np.c_[xi[:,0]*1e+6, FX[:,0]*1e+12, FX[:,1]*1e+12, FX[:,2]*1e+12]
input_train = data[:,0]
output_train = data[:,1:4]

model, loss, acc = train_data(num_hidden_layers, hiddenlayer, 
                            actfun, num_epoch, 
                            input_train, output_train,1,3) 

ref_input = np.linspace(-3, 3, 600).reshape(-1, 1)
pred_output = model.predict(ref_input)
original_data = load_data('X',600) 

plot_multiple_comparison(ref_input, pred_output, original_data[:,0:3]*1e+12, 'F','X')
plot_losses(loss)


#Random Grid
shuffled_indices = np.random.permutation(len(xi))
shuffled_x = xi[shuffled_indices]
shuffled_FX = FX[shuffled_indices]

data = np.c_[shuffled_x[:,0]*1e+6, shuffled_FX[:,0]*1e+12, shuffled_FX[:,1]*1e+12, shuffled_FX[:,2]*1e+12]

per = 0.9
ntot = len(data[:,0])
ntrain = int(ntot*per)

input_train = data[0:ntrain,0]
output_train = data[0:ntrain,1:4]
input_validation = data[ntrain:ntot,0]
output_validation = data[ntrain:ntot,1:4]

model, loss, val_loss, acc = train_data(num_hidden_layers, hiddenlayer, 
                                        actfun, num_epoch, 
                                        input_train, output_train, 
                                        1, 3, input_validation, output_validation)

ref_input = np.linspace(-3, 3, 600).reshape(-1, 1)
pred_output = model.predict(ref_input)

plot_multiple_comparison(ref_input, pred_output, original_data[:,0:3]*1e+12, 'F','X')
plot_losses(loss, val_loss)


# 6 inputs 6 outputs
i_size = 6
o_size = 6

ntot = len(data[:,0])
ntrain = int(ntot*per)

input_train = data[0:ntrain,0:i_size]
output_train = data[0:ntrain,6:6+o_size]
input_validation = data[ntrain:ntot,0:i_size]
output_validation = data[ntrain:ntot,6:6+o_size]

model, loss, val_loss, acc = train_data(num_hidden_layers, hiddenlayer, actfun, num_epoch, input_train, output_train, i_size, o_size, input_validation, output_validation)

N = 600 # Size of reference grid
original_data = load_data('X',N) 

x_ref = np.linspace(-3, 3, N).reshape(-1, 1)
y_ref = np.zeros(N).reshape(-1,1)
z_ref = np.zeros(N).reshape(-1,1)
ang1_ref = np.zeros(N).reshape(-1,1)
ang2_ref = np.zeros(N).reshape(-1,1)

ref_input = np.c_[x_ref, y_ref, z_ref, np.cos(ang2_ref), np.sin(ang2_ref), ang1_ref]
pred_output = model.predict(ref_input)

plot_multiple_comparison(ref_input, pred_output, original_data, 'both', 'X')
plot_losses(loss,val_loss)