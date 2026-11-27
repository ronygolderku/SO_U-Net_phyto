import os
import dask
import cmocean
import statsmodels
import numpy as np
import xarray as xr
import pandas as pd
import colorcet as cc
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib import colors
from sklearn.model_selection import train_test_split
from statsmodels.tsa.seasonal import seasonal_decompose
import statsmodels.api as sm
import glob
import math
import warnings
warnings.filterwarnings("ignore")

import torchvision.transforms as transforms
from torch.utils.data import Dataset, Subset, DataLoader
import torch.optim as optim
import torch


import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.path as mpath
import matplotlib as mpl
mpl.rcParams['font.family'] = 'serif'
plt.rcParams['font.family'] = 'serif'
def train_network(model,dataloaders, criterion ,n_epochs, lr, path_log):
    """
    Train a neural network
    
    Parameters
    ----------
    model : model class object
    dataloaders : tensor Pytorch object containing the X_train, X_valid, Y_train and Y_valid
    criterion : specify the loss function (e.g. torch.nn.MSELoss())
    n_epochs : number of epoch to run
        
    Returns
    -------
    model.pt : the weight of the model stored
    Loss.png : plot of the train and validation loss curve
    train_losses_save.npy : loss values for the train dataset (as plotted on Loss.png)
    valid_losses_save.npy : loss values for the validation dataset (as plotted on Loss.png)
    """ 

    #Get optimizer
    optimizer = optim.Adam(model.parameters(), lr = lr)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.set_default_dtype(torch.float)
    train_losses_save, valid_losses_save = [], [] 
    #valid_loss_min = np.Inf # track change in validation loss
    valid_loss_min = np.inf


    for epoch in range(1, n_epochs+1):
        train_loss = 0.0
        valid_loss = 0.0
        
        model.train()
        for data, target in dataloaders['train']:
            data, target = data.to(device,dtype=torch.float), target.to(device,dtype=torch.float)
            optimizer.zero_grad()

            output = model(data.float())
            output2 = output
            target2 = target

            # Apply the mask land to compute the loss only on the ocean
            mask = np.isnan(target.cpu())
            mask = mask.bool()
            mask = ~mask            
            mask = mask.to(device)
        
            output2 = torch.masked_select(output2, mask)
            target2 = torch.masked_select(target2, mask)           
            # calculate the batch loss
            loss = criterion(output2.float(), target2.float())
            
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
                    
        model.eval()
        for data, target in dataloaders['val']:
            data,target=data.to(device,dtype=torch.float),target.to(device,dtype=torch.float)

            output = model(data.float())            
            output2 = output
            target2 = target
            
            # Apply the mask land to compute the loss only on the ocean
            mask = np.isnan(target.cpu())
            mask = mask.bool()
            mask = ~mask
            mask = mask.to(device)
        
            output2 = torch.masked_select(output2, mask)
            target2 = torch.masked_select(target2, mask)
            
            loss = criterion(output2.float(), target2.float())
            valid_loss += loss.item()
        
        # calculate average losses and store
        train_loss = train_loss/len(dataloaders['train'].sampler)
        valid_loss = valid_loss/len(dataloaders['val'].sampler)
        train_losses_save.append(train_loss)
        valid_losses_save.append(valid_loss)

        # print training/validation statistics 
        print('Epoch: {}/{} \tTraining Loss: {:.6f} \tValidation Loss: {:.6f}'.format(epoch, n_epochs, train_loss, valid_loss))

    # Plot the loss curve
    fig = plt.subplots(1, 1, figsize=(5, 5),sharey = True, tight_layout=True)
    plt.plot(valid_losses_save, label='Validation loss',color='orange')
    plt.plot(train_losses_save, label='Training loss',color='blue', linestyle='dashed')
    plt.legend(frameon=False)
    plt.savefig(path_log +'Loss', dpi= 100,bbox_inches = "tight")
    
    # Save loss values
    np.save(path_log +'train_loss.npy',train_losses_save)
    np.save(path_log +'valid_loss.npy',valid_losses_save)

    # save model if validation loss has decreased
    if valid_loss <= valid_loss_min:
        print('Validation loss decreased ({:.6f} --> {:.6f}).  Saving model.'.format(valid_loss_min,valid_loss))
        torch.save(model.state_dict(), path_log + 'model.pt')   
        valid_loss_min = valid_loss
    del dataloaders

    
def train_val_dataset(X_scaled, Y_scaled, time, val_split, batch_size, log,random_state):
    """
    Split between train and validation function (20% of validation data by default)
    
    Parameters
    ----------
    X : input data scaled
    Y : output data scaled
    time : vector of time to use for the plot of train/validation distribution
    val_split : percentage of data to take in the validation split
    batch_size : size of the batch
    log : path of the working directory to save plots and files
    
    Returns
    -------
    dataloaders : data object containing a split "train" and "val"
    """ 
    transform = transforms.Compose([transforms.ToTensor()])
    dataset = Dataset_XY(X = X_scaled, Y = Y_scaled, transform=transform)
    if random_state=='None':
        train_idx, val_idx = train_test_split(list(range(len(dataset))), test_size=val_split)
    if isinstance(random_state, int):
        train_idx, val_idx = train_test_split(list(range(len(dataset))), test_size=val_split,random_state=random_state)
    if random_state=="stratify":
        train_idx, val_idx = train_test_split(list(range(len(dataset))), test_size=val_split, stratify=time.dt.month)

    datasets = {}
    datasets['train'] = Subset(dataset, train_idx)
    datasets['val'] = Subset(dataset, val_idx)
    dataloaders = {x:DataLoader(datasets[x],batch_size, shuffle=True, num_workers=0) for x in ['train','val']}
    next(iter(dataloaders['train']))
    x,y = next(iter(dataloaders['train']))

    #Plot the train and validation separation in time
    time_train = time[train_idx]
    time_valid = time[val_idx]
    fig, ax = plt.subplots(1, 2, figsize=(10, 5),sharey = True, tight_layout=True)
    ax[0].hist([time_train,time_valid],label = ['train (' + str(len(time_train)) + ')','val (' + str(len(time_valid)) + ')'])
    ax[0].legend()
    ax[1].hist([time_train.dt.month,time_valid.dt.month],bins = 12)
    plt.savefig(log + 'Train_valid_time', dpi= 100,bbox_inches = "tight")
    plt.close()
    del X_scaled
    del Y_scaled
    return dataloaders


class Dataset_XY(Dataset):
    
    def __init__(self, X, Y , transform=None):
        """
        Args:
            root_folder (String): path to input and output files
            input_file (String): npy array of the input data to be used by the NN
            output_file (String): npy array of the output data to be use by the NN
            transform (callable, Optional): Optional transform to be applied on
            a sample
            The size of input are by default : time x lat x lon x variable
            The size of output are by default : time x lat x lon
        """
        self.input_arr = X
        self.output_arr = Y
        self.transform = transform
        
    def __len__(self):
        return self.input_arr.shape[0]
    
    def __getitem__(self, idx):
        X = self.input_arr[idx,...]
        Y = self.output_arr[idx,...]
        
        if self.transform:
            X =  self.transform(X)
            Y =  self.transform(Y)
        
        return X,Y
    
class Dataset_X(Dataset):
    def __init__(self, X , transform=None):
        """
        Args:
            root_folder (String): path to input and output files
            input_file (String): npy array of the input data to be used by the NN
            output_file (String): npy array of the output data to be use by the NN
            transform (callable, Optional): Optional transform to be applied on
            a sample
            The size of input are by default : time x lat x lon x variable
            The size of output are by default : time x lat x lon
        """
        self.input_arr = X
        self.transform = transform
        
    def __len__(self):
        return self.input_arr.shape[0]
    
    def __getitem__(self, idx):
        X = self.input_arr[idx,...]
        
        if self.transform:
            X =  self.transform(X)
        
        return X

def chloro_prediction(ds_input,model,log,d1_pred,d2_pred,Xm,Xstd,Cm,Cstd,var_input):
#def chloro_prediction(ds_input, model, log, d1_pred, d2_pred, X_clim, C_clim, var_input):
    """
    Compute predictions of chlorophyl from ds_input, using the model.
    
    Parameters
    ----------
    ds_input : input data
    log : path of the working directory to save plots and files
    d1,d2 : test period interval
    Xm, Xstd,Cm, Cstd : Scalers for input and for chlorophyl, computed on the train dataset.
    var_input : list of variable inputs
    
    Returns
    -------
    Chloro_pred_time.nc : netcdf Xarray files of chlorophyl maps predicted by months
    """ 
    torch.cuda.empty_cache() 

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if not os.path.exists(log + 'Chloro_pred/'):
        os.makedirs(log + 'Chloro_pred/')
    #Load the weight of the trained model
    model.load_state_dict(torch.load(log + 'model.pt',map_location=torch.device('cpu')))    
    model.eval()
    
    x_test = ds_input.sel(time = slice(d1_pred,d2_pred))
    x_test   = x_test.fillna(0)
    # Apply training climatology
    # x_anom = x_test.groupby('time.month') - X_clim

    # n_channel = len(var_input)
    # X_scaled = np.zeros([
    #     x_anom.time.size,
    #     x_anom.latitude.size,
    #     x_anom.longitude.size,
    #     n_channel
    # ], dtype='float32')

    # for i, v in enumerate(var_input):
    #     X_scaled[:, :, :, i] = x_anom[v].data.astype('float32')
    x_scaled = (x_test - Xm)/Xstd

    #Create X ndarray and fill with scaled variables
    n_channel = len(var_input)
    X_scaled = np.zeros([x_scaled.time.size,
                         x_scaled.latitude.size,
                         x_scaled.longitude.size,
                         n_channel], dtype='float32')
    i = 0
    for v in var_input:
        X_scaled[:,:,:,i] = x_scaled[v].data.astype('float32')
        i+=1

    #Predict chloro months by months
    for i in np.arange(0,len(x_test.time)):
        X_batch = np.expand_dims(X_scaled[i,:,:,:],axis = 0)
        transform = transforms.Compose([transforms.ToTensor()])
        dataset = Dataset_X(X = X_batch, transform=transform)
        test_loader = DataLoader(dataset, batch_size = 1, sampler=None, num_workers=0)

        #Prediction and save test chlorophyl maps
        for inputs in test_loader:
            inputs = inputs.to(device,dtype=torch.float)
            outputs = model(inputs.float()).detach()
            chl = outputs.cpu().numpy().squeeze() 
            chl = chl*Cstd.compute().data + Cm.compute().data
            #chl_anom = outputs.cpu().numpy().squeeze()
            # Add back the climatology for the current month
            # current_time = x_test.time.isel(time=i)
            # month = current_time.dt.month.values
            # chl = chl_anom + C_clim.sel(month=month).data
            chl = np.exp(chl)

            #Assign prediction to dataset, remove land mask and save
            y_pred = xr.Dataset(
                    data_vars={'chloro_pred':    (('time', 'latitude', 'longitude' ), np.expand_dims(chl, 0))},
                    coords={ 'time':np.atleast_1d(x_test.time.isel(time = i)),
                            'longitude': x_test.longitude,
                            'latitude': x_test.latitude})
            y_pred = y_pred.where(ds_input.mask == 1)
            y_pred.to_netcdf(log +'Chloro_pred/Chloro_pred_' + str(y_pred.isel(time = 0).time.data)[0:10] + '.nc')
            y_pred.close()

def test_metrics(ds_out, log, d1_test, d2_test):
    """
    Compute test metrics.
    
    Parameters
    ----------
    ds_out : output data to compare with 
    log : path of the working directory to load prediction and save plots and files
    d1,d2 : test period interval
    
    Returns
    -------
    Metrics.csv : Table of metrics computed 
    """ 
    # Load test data
    y_test = ds_out.sel(time=slice(d1_test, d2_test)).load()
    y_pred = xr.open_mfdataset(log + 'Chloro_pred/Chloro_pred_*.nc')
    y_pred = y_pred.sel(time=slice(d1_test, d2_test)).load()
    y_pred = y_pred.assign_coords(time=pd.to_datetime(y_pred.time.dt.strftime('%Y-%m-01')))
    
    # print("Checking y_test:", y_test)
    # print("Checking y_pred:", y_pred)
    
    # Mask predicted values where observation is missing
    mask = np.isnan(y_test.chloro)  # Remove predicted Clouds and missing data
    mask = ~mask  

    # print("Mask shape:", mask.shape)
    # print("Mask True count:", mask.values.sum())
    
    y_pred = y_pred.where(mask == 1)
    # print("Checking after the mask:", y_pred)

    # Stack and drop NaNs
    obs = y_test.chloro.stack(n_prof=("longitude", "latitude", "time"))
    # print("obs shape before dropna:", obs.shape)
    with dask.config.set(**{'array.slicing.split_large_chunks': False}):
        obs = obs.dropna(dim="n_prof", how="all")
        # print("obs shape after dropna:", obs.shape)

    pred = y_pred.chloro_pred.stack(n_prof=("longitude", "latitude", "time"))
    # print("pred shape before dropna:", pred.shape)
    with dask.config.set(**{'array.slicing.split_large_chunks': False}):
        pred = pred.dropna(dim="n_prof", how="all").compute()
        # print("pred shape after dropna:", pred.shape)
    
    # Filter out values that would result in -inf in log space
    valid_log_mask = (~np.isinf(obs)) & (~np.isinf(pred))
    obs = obs.where(valid_log_mask, drop=True)
    pred = pred.where(valid_log_mask, drop=True)

    # print("obs shape after valid_log_mask:", obs.shape)
    # print("pred shape after valid_log_mask:", pred.shape)

    
    # Apply log transform
    obs = np.log(obs)
    pred = np.log(pred)
    # Replace -inf with -10 (for CanESM5 CMIP model)
    obs = obs.where(~np.isinf(obs), other=-10)


    # print("obs shape after log transform:", obs.shape)
    # print("pred shape after log transform:", pred.shape)

    reg = stats.linregress(obs,pred)
    slope     = reg.slope.round(2)
    intercept = reg.intercept.round(2)
    rvalue    = reg.rvalue
    r2        = (rvalue**2).round(2)
    rmse      = np.sqrt(((obs - pred) ** 2).mean()).round(2).compute().data
    mae       = np.abs((obs - pred)).mean().round(2).compute().data
    
    df = pd.DataFrame([r2, rmse, mae, slope], columns=['Test (' + d1_test + ' to ' + d2_test + ')'],
                      index=["R$^{2}$", "RMSE", "MAE", "Regression Slope"])
    df.to_csv(log + 'Metrics.csv')

# Custom Antarctic map function
def antarctic_map(ax):
    def plot_text(p1, p2, ax, ang_d, txt):
        l1 = np.array((p1[0], p1[1]))
        l2 = np.array((p2[0], p2[1]))
        th1 = ax.text(l1[0], l1[1], txt, fontsize=10,
                      transform=nonproj,
                      ha="center",
                      rotation=ang_d, rotation_mode='anchor')

    import cartopy.crs as ccrs
    nonproj = ccrs.PlateCarree()
    
    # Set the extent and add features
    ax.set_extent([-180, 180, -90, -40], nonproj)
    ax.add_feature(cfeature.LAND, color='darkgrey')
    ax.add_feature(cfeature.OCEAN, color='lightblue')
    ax.add_feature(cfeature.COASTLINE, linewidth=1.25)
    
    # Add gridlines with labels and custom style
    ax.gridlines(nonproj, draw_labels=False, linewidth=1, xlocs=range(-180, 171, 30), ylocs=[],
                  color='gray', alpha=0.5, linestyle='--', zorder=10)
    ax.gridlines(nonproj, draw_labels=True, linewidth=1, xlocs=[], ylocs=range(-90, -40, 10),
                  color='gray', alpha=0.5, linestyle='--', zorder=10)

    theta = np.linspace(0, 2 * np.pi, 100)
    center, radius = [0.5, 0.5], 0.5
    verts = np.vstack([np.sin(theta), np.cos(theta)]).T
    circle = mpath.Path(verts * radius + center)
    ax.set_boundary(circle, transform=ax.transAxes)

    # for lon in range(-180, 180, 30):
    #     lat = -33  # determined by inspection

    #     a1, a2 = -29.5, -39  # text anchor for general use ...
    #     # ... need adjustments in some cases

    #     if lon >= 90 and lon <= 170:
    #         plot_text([lon, a1 + 2.35], [lon, a2], ax, -lon - 180, str(lon) + "°E")
    #         # Special rotation+shift
    #     elif lon < -90 and lon >= -170:
    #         # Need a1+2 to move texts in line with others
    #         plot_text([lon, a1 + 2.5], [lon, a2], ax, -lon + 180, str(-lon) + "°W")
    #         # Special rotation+shift
    #     elif lon > 0:
    #         plot_text([lon, a1], [lon, a2], ax, -lon, str(lon) + "°E")
    #     elif lon == 0:
    #         plot_text([lon, a1], [lon, a2], ax, lon, str(lon) + "°")
    #     elif lon == -180:
    #         plot_text([lon, a1 + 2.2], [lon, a2], ax, lon + 180, str(-lon) + "°")
    #     else:
    #         plot_text([lon, a1], [lon, a2], ax, -lon, str(-lon) + "°W")
        # Plot text labels outside circular boundary
    for lon in range(-180, 180, 30):
        lat = -43  # determined by inspection

        a1, a2 = -39.5, -49  # text anchor for general use ...
        # ... need adjustments in some cases

        if lon >= 90 and lon <= 170:
            plot_text([lon, a1 + 2.35], [lon, a2], ax, -lon - 180, str(lon) + "°E")
            # Special rotation+shift
        elif lon < -90 and lon >= -170:
            # Need a1+2 to move texts in line with others
            plot_text([lon, a1 + 2.5], [lon, a2], ax, -lon + 180, str(-lon) + "°W")
            # Special rotation+shift
        elif lon > 0:
            plot_text([lon, a1], [lon, a2], ax, -lon, str(lon) + "°E")
        elif lon == 0:
            plot_text([lon, a1], [lon, a2], ax, lon, str(lon) + "°")
        elif lon == -180:
            plot_text([lon, a1 + 2.2], [lon, a2], ax, lon + 180, str(-lon) + "°")
        else:
            plot_text([lon, a1], [lon, a2], ax, -lon, str(-lon) + "°W")
            
            
    return ax


def plot_trend(ds_out, ds_input, output, input_name, log, d1_pred, d2_pred, d1_train, d2_train, d1_test, d2_test, t):
    """
    Plot trends of chlorophyll observed or modeled and predicted by the NN.
    Plot one timestep map of chlorophyll observed or modeled and predicted by the NN.
    Plot spatial mean maps for full, training, and testing periods.
    Plot scatter plots for ocean basins and latitude bands.
    Plot spatial NRMSE and correlation maps for full, training, and testing periods.
    Plot time-averaged spatial maps of input variables (sst, mlotst, wind_speed, sla, par).
    Plot seasonal climatology maps for chlorophyll (full, training, testing periods).

    Parameters
    ----------
    ds_out : output data to compare with
    ds_input : input dataset containing variables like sst, mlotst, wind_speed, sla, par
    output : type of output data (e.g., "globcolor_cmems")
    input_name : name of the input dataset for labeling
    log : path of the working directory to load prediction and save plots and files
    d1_pred, d2_pred : period interval predicted, to plot
    d1_train, d2_train : period interval trained on
    d1_test, d2_test : period interval for testing
    t : date to be plotted on the map
    
    Returns
    -------
    Trend_mean.png, Trend_median.png : one with the median trend and one with the mean.
    Chloro_map_t.png : Map of chloro observed, chloro predicted by the NN, difference of the two.
    Chloro_mean_full.png : Spatial mean maps for full period (predicted, observed, difference).
    Chloro_mean_train.png : Spatial mean maps for training period.
    Chloro_mean_test.png : Spatial mean maps for testing period.
    Scatter_basins.png : Scatter plots for ocean basins.
    Scatter_basins_periods.png : Scatter plots for ocean basins by training/testing periods.
    Scatter_lat_bands.png : Scatter plots for latitude bands.
    Spatial_metrics.png : Spatial NRMSE and correlation maps for full, training, and testing periods.
    Input_vars_avg.png : Time-averaged spatial maps of input variables.
    Chloro_seas_full.png : Seasonal climatology maps for full period.
    Chloro_seas_train.png : Seasonal climatology maps for training period.
    Chloro_seas_test.png : Seasonal climatology maps for testing period.
    Hovmoller_Indian.png, Hovmoller_Atlantic.png, Hovmoller_Pacific.png : Hovmöller plots for each basin
    """
    import xarray as xr
    import numpy as np
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import cmocean
    import matplotlib.colors as colors
    import pandas as pd
    from scipy.stats import linregress
    from sklearn.metrics import mean_squared_error
    from matplotlib.colors import BoundaryNorm

    def month_to_season(df, lst_seas):
        # Define the seasons and corresponding months
        seasons = ['JFM', 'AMJ', 'JAS', 'OND']
        months = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]]
    
        ntime, nlat, nlon = df.shape
        nseas = len(lst_seas)
        df_seas = xr.DataArray(np.empty((nseas, int(ntime / 12), nlat, nlon)),
                               [lst_seas, df['time.year'][::12], df.latitude, df.longitude], dims=['season', 'year', 'latitude', 'longitude'])
        for seas in lst_seas:
            if seas not in seasons:
                raise ValueError('Undefined season {}'.format(seas))
    
            mon = list(months[y] for y in range(len(seasons)) if seas == seasons[y])
    
            if seas == 'JFM':
                df_seas.sel(season=seas)[:] = np.array((df[mon[0][0]::12, :, :].values
                                                       + df[mon[0][1]::12, :, :].values
                                                       + df[mon[0][2]::12, :, :].values) / 3)
            elif seas == 'OND':
                df_seas.sel(season=seas)[:] = np.array((df[mon[0][0]::12, :, :].values
                                                       + df[mon[0][1]::12, :, :].values
                                                       + df[mon[0][2]::12, :, :].values) / 3)
            else:
                df_seas.sel(season=seas)[:] = np.array((df[mon[0][0]::12, :, :].values
                                                       + df[mon[0][1]::12, :, :].values
                                                       + df[mon[0][2]::12, :, :].values) / 3)
        return df_seas

    # Define custom colormap and norm for spatial mean maps
    color_values = [
        [147,0,108], [111,0,144], [72,0,183], [33,0,222], [0,10,255], [0,74,255],
        [0,144,255], [0,213,255], [0,255,215], [0,255,119], [0,255,15], [96,255,0],
        [200,255,0], [255,235,0], [255,183,0], [255,131,0], [255,79,0], [255,31,0],
        [230,0,0], [165,0,0], [105,0,0]
    ]
    sample_values = [0.0405927390978, 0.08511153517746066, 0.1018493234759939,
                     0.143259381777070279, 0.1647886418593687446, 0.1831451603621097,
                     0.20029112852033921, 0.213464383750438, 0.2364794954661175,
                     0.250882852380362497, 0.2604533847704508146, 0.276561070836975002,
                     0.297086359751581525, 0.3261169989723918, 0.33049610500045872,
                     0.5011261431529367, 0.64106633340013, 0.711407543621453,
                     0.865646919990738, 0.912969492356, 1.0]
    cmap = colors.ListedColormap(np.array(color_values)/255.0)
    norm = colors.BoundaryNorm(sample_values, len(sample_values))

    # Load and prepare data
    y_pred = xr.open_mfdataset(log + 'Chloro_pred/Chloro_pred_*.nc')
    y_pred = y_pred.assign_coords(time=pd.to_datetime(y_pred.time.dt.strftime('%Y-%m-01')))
    y_pred = y_pred.sel(time=slice(d1_pred, d2_pred)).load()
    y_test = ds_out.sel(time=slice(d1_pred, d2_pred)).load()
    y_test = y_test.where(ds_out.mask == 1)

    # Compute weighted mean by timestep for test data
    weights = np.cos(np.deg2rad(y_test.latitude))
    weights.name = "weights"
    y_testw = y_test.chloro.weighted(weights)
    chloro_qua = y_testw.quantile(dim=("longitude", "latitude"), q=0.5)
    chloro_mean = y_testw.mean(dim=("longitude", "latitude"))
    y_test = y_test.assign(variables={"chloro_qua": (('time'), chloro_qua.data)}) 
    y_test = y_test.assign(variables={"chloro_mean": (('time'), chloro_mean.data)}) 

    # Clouds/missing data
    mask = np.isnan(y_test.chloro) 
    if output == "globcolor_cmems":     
        mask1 = xr.DataArray(False, dims=("longitude", "latitude", "time"), 
                             coords={"longitude": mask.longitude, "latitude": mask.latitude, 
                                     "time": y_pred.time.sel(time=slice(d1_pred, y_test.time[0]-1))})
        mask = xr.concat([mask, mask1], dim="time")

    y_pred = y_pred.where(mask == False)
    print("after masking in trend plot:", y_pred)

    # Mean and median for prediction
    weights = np.cos(np.deg2rad(y_pred.latitude))
    weights.name = "weights"
    y_predw = y_pred.chloro_pred.weighted(weights)
    chloro_mean = y_predw.mean(dim=['longitude', 'latitude'])
    chloro_qua = y_predw.quantile(dim=['longitude', 'latitude'], q=0.5)

    y_pred_mean = xr.Dataset(coords={'time': y_pred.time})
    y_pred_qua = xr.Dataset(coords={'time': y_pred.time})
    y_pred_mean = y_pred_mean.assign(variables={"chloro_mean": (('time'), chloro_mean.data)})
    y_pred_qua = y_pred_qua.assign(variables={"chloro_qua": (('time'), chloro_qua.data)})
        
    y_pred_mean.to_netcdf(log + 'pred_mean.nc')
    y_pred_qua.to_netcdf(log + 'pred_median.nc')

    # Plots of Median and Mean
    fig, ax = plt.subplots(nrows=2, ncols=1, figsize=(20, 10), dpi=80, facecolor='w', edgecolor='k')
    y_pred_mean.chloro_mean.plot(ax=ax[0], label='pred mean', color='tab:red')
    y_test.chloro_mean.plot(ax=ax[0], label=input_name + ' mean', color='black')
    y_pred_qua.chloro_qua.plot(ax=ax[1], label='pred median', color='tab:red')
    y_test.chloro_qua.plot(ax=ax[1], label=input_name + ' median', color='black')
    for i in np.arange(2):
        ax[i].legend()
        ax[i].grid()
        ax[i].set_xlim([pd.to_datetime(d1_pred), pd.to_datetime(d2_pred)])
        ax[i].axvline(x=pd.to_datetime(d1_train), linestyle='--', color='grey')
        ax[i].axvline(x=pd.to_datetime(d2_train), linestyle='--', color='grey')
    plt.savefig(log + 'Mean_Median.png', dpi=100, bbox_inches="tight")
    plt.close()

    # Plot the single timestep maps
    y_test_t = y_test.sel(time=t)
    y_pred_t = y_pred.sel(time=t)
    cm_time = plt.cm.get_cmap('rainbow')
    norm_time = colors.LogNorm(vmin=0.01, vmax=10)
    
    fig, ax = plt.subplots(nrows=1, ncols=3, figsize=(18, 9), dpi=80, facecolor='w', edgecolor='k', 
                           subplot_kw={'projection': ccrs.SouthPolarStereo()})
    for a in ax:
        antarctic_map(a)
    y_pred_t.chloro_pred.plot(ax=ax[1], cmap=cm_time, norm=norm_time, transform=ccrs.PlateCarree(), 
                              cbar_kwargs={"orientation": "horizontal", "pad": 0.05, "shrink": 0.8, "label": "Predicted Chl-a"})
    y_test_t.chloro.plot(ax=ax[0], cmap=cm_time, norm=norm_time, transform=ccrs.PlateCarree(), 
                         cbar_kwargs={"orientation": "horizontal", "pad": 0.05, "shrink": 0.8, "label": "Satellite Chl-a"})
    date_str = str(y_pred_t.time.data[0])[:10]
    ax[0].set_title('Chloro ' + input_name + ', ' + date_str, pad=20)
    ax[1].set_title('Chloro pred, ' + date_str, pad=20)
    (y_pred_t.chloro_pred - y_test_t.chloro).plot(ax=ax[2], cmap=cmocean.cm.balance, vmin=-0.5, vmax=0.5, 
                                                  transform=ccrs.PlateCarree(), 
                                                  cbar_kwargs={"orientation": "horizontal", "pad": 0.05, "shrink": 0.8, "label": "Predicted-Satellite"})
    ax[2].set_title('Chloro pred - ' + input_name + ', ' + date_str, pad=20)
    plt.savefig(log + 'Chloro_map_' + t + '.png', dpi=100, bbox_inches="tight")
    plt.close()

    # Spatial Mean Maps - Full Period
    sat_chloro_mean = y_test.chloro.mean(dim="time")
    pred_chloro_mean = y_pred.chloro_pred.mean(dim="time")
    fig, ax = plt.subplots(nrows=1, ncols=3, figsize=(13.5,6.5), dpi=300, 
                           subplot_kw={'projection': ccrs.SouthPolarStereo()})
    for a in ax:
        antarctic_map(a)
    sat_chloro_mean.plot(ax=ax[0], cmap=cmap, norm=norm, transform=ccrs.PlateCarree(), 
                         cbar_kwargs={"orientation": "horizontal", "pad": 0.05, "shrink": 1, "label": "Satellite Chl-a (mg m⁻³)"})
    ax[0].set_title(f"Satellite Mean Chl-a ({d1_pred[:4]}–{d2_pred[:4]})", pad=20)
    ax[0].text(-0.05, 1.05, 'a)', transform=ax[0].transAxes, fontsize=14, fontweight='bold', va='top')
    
    pred_chloro_mean.plot(ax=ax[1], cmap=cmap, norm=norm, transform=ccrs.PlateCarree(), 
                          cbar_kwargs={"orientation": "horizontal", "pad": 0.05, "shrink": 1, "label": "Reconstructed Chl-a (mg m⁻³)"})
    ax[1].set_title(f"Reconstructed Mean Chl-a ({d1_pred[:4]}–{d2_pred[:4]})", pad=20)
    ax[1].text(-0.05, 1.05, 'b)', transform=ax[1].transAxes, fontsize=14, fontweight='bold', va='top')
    
    (pred_chloro_mean - sat_chloro_mean).plot(ax=ax[2], cmap=cmocean.cm.balance, vmin=-0.5, vmax=0.5, 
                                              transform=ccrs.PlateCarree(), 
                                              cbar_kwargs={"orientation": "horizontal", "pad": 0.05, "shrink": 1, "label": "Difference (Recons. - Sat.) (mg m⁻³)"})
    ax[2].set_title(f"Chl-a Difference (Recons. - Sat.) ({d1_pred[:4]}–{d2_pred[:4]})", pad=20)
    ax[2].text(-0.05, 1.05, 'c)', transform=ax[2].transAxes, fontsize=14, fontweight='bold', va='top')
    plt.rcParams['font.family'] = 'serif'
    plt.tight_layout()
    plt.savefig(log + 'Chloro_mean_full.png', dpi=300, bbox_inches="tight")
    plt.close()

    # Spatial Mean Maps - Training Period
    y_test_train = y_test.sel(time=slice(d1_train, d2_train))
    y_pred_train = y_pred.sel(time=slice(d1_train, d2_train))
    sat_mean_train = y_test_train.chloro.mean(dim="time")
    pred_mean_train = y_pred_train.chloro_pred.mean(dim="time")
    diff_train = pred_mean_train - sat_mean_train
    fig, ax = plt.subplots(nrows=1, ncols=3, figsize=(18, 9), dpi=80, facecolor='w', edgecolor='k', 
                           subplot_kw={'projection': ccrs.SouthPolarStereo()})
    for a in ax:
        antarctic_map(a)
    sat_mean_train.plot(ax=ax[0], cmap=cmap, norm=norm, transform=ccrs.PlateCarree(), 
                        cbar_kwargs={"orientation": "horizontal", "pad": 0.05, "shrink": 0.8, "label": "Chl-a Sat (mg m⁻³)"})
    ax[0].set_title(f"Satellite Chl-a Mean ({d1_train[:4]}–{d2_train[:4]})", pad=20)
    pred_mean_train.plot(ax=ax[1], cmap=cmap, norm=norm, transform=ccrs.PlateCarree(), 
                         cbar_kwargs={"orientation": "horizontal", "pad": 0.05, "shrink": 0.8, "label": "Chl-a Pred (mg m⁻³)"})
    ax[1].set_title(f"Predicted Chl-a Mean ({d1_train[:4]}–{d2_train[:4]})", pad=20)
    diff_train.plot(ax=ax[2], cmap=cmocean.cm.balance, vmin=-0.5, vmax=0.5, transform=ccrs.PlateCarree(), 
                    cbar_kwargs={"orientation": "horizontal", "pad": 0.05, "shrink": 0.8, "label": "Chl-a Difference (Pred - Sat)"})
    ax[2].set_title(f"Chl-a Difference (Pred - Sat) ({d1_train[:4]}–{d2_train[:4]})", pad=20)
    plt.tight_layout()
    plt.savefig(log + 'Chloro_mean_train.png', dpi=100, bbox_inches="tight")
    plt.close()

    # Spatial Mean Maps - Testing Period
    y_test_test = y_test.sel(time=slice(d1_test, d2_test))
    y_pred_test = y_pred.sel(time=slice(d1_test, d2_test))
    sat_mean_test = y_test_test.chloro.mean(dim="time")
    pred_mean_test = y_pred_test.chloro_pred.mean(dim="time")
    diff_test = pred_mean_test - sat_mean_test
    fig, ax = plt.subplots(nrows=1, ncols=3, figsize=(18, 9), dpi=80, facecolor='w', edgecolor='k', 
                           subplot_kw={'projection': ccrs.SouthPolarStereo()})
    for a in ax:
        antarctic_map(a)
    sat_mean_test.plot(ax=ax[0], cmap=cmap, norm=norm, transform=ccrs.PlateCarree(), 
                       cbar_kwargs={"orientation": "horizontal", "pad": 0.05, "shrink": 0.8, "label": "Chl-a Sat (mg m⁻³)"})
    ax[0].set_title(f"Satellite Chl-a Mean ({d1_test[:4]}–{d2_test[:4]})", pad=20)
    pred_mean_test.plot(ax=ax[1], cmap=cmap, norm=norm, transform=ccrs.PlateCarree(), 
                        cbar_kwargs={"orientation": "horizontal", "pad": 0.05, "shrink": 0.8, "label": "Chl-a Pred (mg m⁻³)"})
    ax[1].set_title(f"Predicted Chl-a Mean ({d1_test[:4]}–{d2_test[:4]})", pad=20)
    diff_test.plot(ax=ax[2], cmap=cmocean.cm.balance, vmin=-0.5, vmax=0.5, transform=ccrs.PlateCarree(), 
                   cbar_kwargs={"orientation": "horizontal", "pad": 0.05, "shrink": 0.8, "label": "Chl-a Difference (Pred - Sat)"})
    ax[2].set_title(f"Chl-a Difference (Pred - Sat) ({d1_test[:4]}–{d2_test[:4]})", pad=20)
    plt.tight_layout()
    plt.savefig(log + 'Chloro_mean_test.png', dpi=100, bbox_inches="tight")
    plt.close()

    # Scatter Plots - Ocean Basins
    basins = {
        "Pacific (150°E-60°W)": [slice(150, 180), slice(-180, -60)],
        "Atlantic (60°W-30°E)": slice(-60, 30),
        "Indian (30°E-150°E)": slice(30, 150)
    }
    fig, axs = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True)
    fig.subplots_adjust(wspace=0.3)
    for i, (basin_name, lon_slice) in enumerate(basins.items()):
        if isinstance(lon_slice, list):
            sat_sel = xr.concat([y_test.sel(longitude=ls) for ls in lon_slice], dim='longitude')
            pred_sel = xr.concat([y_pred.sel(longitude=ls) for ls in lon_slice], dim='longitude')
        else:
            sat_sel = y_test.sel(longitude=lon_slice)
            pred_sel = y_pred.sel(longitude=lon_slice)
        sat_flat = sat_sel.chloro.values.flatten()
        pred_flat = pred_sel.chloro_pred.values.flatten()
        mask = ~np.isnan(sat_flat) & ~np.isnan(pred_flat)
        sat_clean = sat_flat[mask]
        pred_clean = pred_flat[mask]
        sat_log = np.log10(sat_clean + 1e-6)
        pred_log = np.log10(pred_clean + 1e-6)
        slope, intercept, r_value, _, _ = linregress(sat_log, pred_log)
        rmse = np.sqrt(mean_squared_error(sat_log, pred_log))
        r2 = r_value ** 2
        hb = axs[i].hexbin(sat_log, pred_log, gridsize=60, cmap='viridis', bins='log')
        cbar = fig.colorbar(hb, ax=axs[i])
        cbar.ax.set_title('log10(N)', fontsize=10)
        min_val = min(sat_log.min(), pred_log.min())
        max_val = max(sat_log.max(), pred_log.max())
        axs[i].plot([min_val, max_val], [min_val, max_val], 'r--')
        axs[i].plot([min_val, max_val], slope * np.array([min_val, max_val]) + intercept, 'k-')
        stats_text = '\n'.join((
            r'$R^2=%.2f$' % r2,
            r'$RMSE=%.2f$' % rmse,
            r'$Slope=%.2f$' % slope,
        ))
        axs[i].text(min_val + 0.05, max_val - 0.01, stats_text, fontsize=11, va='top')
        axs[i].set_title(f"{basin_name} Sector")
        axs[i].set_xlabel("Satellite Chl-a")
        axs[i].text(-0.05, 1.06, chr(97 + i) + ')', transform=axs[i].transAxes, fontsize=14, fontweight='bold', va='top')
    axs[0].set_ylabel("Reconstructed Chl-a")
    plt.rcParams['font.family'] = 'serif'
    plt.tight_layout()
    plt.savefig(log + 'Scatter_basins.png', dpi=100, bbox_inches="tight")
    plt.close()

    # Scatter Plots - Ocean Basins by Training/Testing Periods
    periods = {
        f"Training ({d1_train[:4]}–{d2_train[:4]})": slice(d1_train, d2_train),
        f"Testing ({d1_test[:4]}–{d2_test[:4]})": slice(d1_test, d2_test)
    }
    fig, axs = plt.subplots(nrows=2, ncols=3, figsize=(11, 7), sharex=True, sharey=True)
    fig.subplots_adjust(wspace=0.3, hspace=0.3)
    label_counter = 0
    for row_idx, (period_name, time_slice) in enumerate(periods.items()):
        sat_period = y_test.sel(time=time_slice)
        pred_period = y_pred.sel(time=time_slice)
        for col_idx, (basin_name, lon_slice) in enumerate(basins.items()):
            ax = axs[row_idx, col_idx]
            if isinstance(lon_slice, list):
                sat_sel = xr.concat([sat_period.sel(longitude=ls) for ls in lon_slice], dim='longitude')
                pred_sel = xr.concat([pred_period.sel(longitude=ls) for ls in lon_slice], dim='longitude')
            else:
                sat_sel = sat_period.sel(longitude=lon_slice)
                pred_sel = pred_period.sel(longitude=lon_slice)
            sat_flat = sat_sel.chloro.values.flatten()
            pred_flat = pred_sel.chloro_pred.values.flatten()
            mask = ~np.isnan(sat_flat) & ~np.isnan(pred_flat)
            sat_clean = sat_flat[mask]
            pred_clean = pred_flat[mask]
            sat_log = np.log10(sat_clean + 1e-6)
            pred_log = np.log10(pred_clean + 1e-6)
            slope, intercept, r_value, _, _ = linregress(sat_log, pred_log)
            rmse = np.sqrt(mean_squared_error(sat_log, pred_log))
            r2 = r_value ** 2
            hb = ax.hexbin(sat_log, pred_log, gridsize=60, cmap='viridis', bins='log')
            min_val = min(sat_log.min(), pred_log.min())
            max_val = max(sat_log.max(), pred_log.max())
            ax.plot([min_val, max_val], [min_val, max_val], 'r--', label="1:1 Line")
            ax.plot([min_val, max_val], slope * np.array([min_val, max_val]) + intercept, 'k-', label="Fit")
            stats_text = '\n'.join((
                r'$R^2=%.2f$' % r2,
                r'$RMSE=%.2f$' % rmse,
                r'$Slope=%.2f$' % slope,
            ))
            ax.text(min_val + 0.05, max_val - 0.01, stats_text, fontsize=10, va='top')
            ax.set_title(f"{basin_name} Sector\n{period_name}", fontsize=12)
            if row_idx == 1:
                ax.set_xlabel("Satellite Chl-a", fontsize=11)
            if col_idx == 0:
                ax.set_ylabel("Reconstructed Chl-a", fontsize=11)
            cbar = fig.colorbar(hb, ax=ax, orientation='vertical', shrink=0.8)
            cbar.ax.set_title('log10(N)', fontsize=10, x=1.8)
            ax.text(-0.05, 1.05, chr(97 + label_counter) + ')', transform=ax.transAxes, fontsize=14, fontweight='bold', va='top')
            label_counter += 1
    plt.rcParams['font.family'] = 'serif'
    plt.tight_layout()
    plt.savefig(log + 'Scatter_basins_periods.png', dpi=100, bbox_inches="tight")
    plt.close()

    # # Scatter Plots - Latitude Bands
    lat_bands = {
        "30°S–40°S": slice(-30, -40),
        "40°S–50°S": slice(-40, -50),
        "50°S–60°S": slice(-50, -60),
        "60°S–70°S": slice(-60, -70),
    }
    fig, axs = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
    fig.subplots_adjust(hspace=0.3, wspace=0.3)
    for i, (band_name, lat_slice) in enumerate(lat_bands.items()):
        row = i // 2
        col = i % 2
        ax = axs[row, col]
        sat_sel = y_test.sel(latitude=lat_slice)
        pred_sel = y_pred.sel(latitude=lat_slice)
        sat_flat = sat_sel.chloro.values.flatten()
        pred_flat = pred_sel.chloro_pred.values.flatten()
        mask = ~np.isnan(sat_flat) & ~np.isnan(pred_flat)
        sat_clean = sat_flat[mask]
        pred_clean = pred_flat[mask]
        sat_log = np.log10(sat_clean + 1e-6)
        pred_log = np.log10(pred_clean + 1e-6)
        slope, intercept, r_value, _, _ = linregress(sat_log, pred_log)
        rmse = np.sqrt(mean_squared_error(sat_log, pred_log))
        r2 = r_value ** 2
        hb = ax.hexbin(sat_log, pred_log, gridsize=60, cmap='viridis', bins='log')
        cbar = fig.colorbar(hb, ax=ax, shrink=0.9)
        cbar.ax.set_title('log10(N)', fontsize=10)
        min_val = min(sat_log.min(), pred_log.min())
        max_val = max(sat_log.max(), pred_log.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--')
        ax.plot([min_val, max_val], slope * np.array([min_val, max_val]) + intercept, 'k-')
        stats_text = '\n'.join((
            r'$R^2=%.2f$' % r2,
            r'$RMSE=%.2f$' % rmse,
            r'$Slope=%.2f$' % slope,
        ))
        ax.text(min_val + 0.05, max_val - 0.01, stats_text, fontsize=11, va='top')
        ax.set_title(f"Lat Band: {band_name}")
        ax.set_xlabel("Log10(Satellite CHL)")
        ax.set_ylabel("Log10(Predicted CHL)")
    plt.tight_layout()
    plt.savefig(log + 'Scatter_lat_bands.png', dpi=100, bbox_inches="tight")
    plt.close()

    # Spatial Metrics: NRMSE and Correlation
    # Full Period
    target_full = y_test['chloro'].sel(time=slice(d1_pred, d2_pred))
    pred_full = y_pred['chloro_pred'].sel(time=slice(d1_pred, d2_pred))
    nrmse_map = np.sqrt(np.nanmean((pred_full - target_full) ** 2, axis=0)) / np.nanmean(target_full, axis=0)
    chloro_corr = xr.corr(target_full, pred_full, dim='time')

    # Training Period
    target_train = y_test['chloro'].sel(time=slice(d1_train, d2_train))
    pred_train = y_pred['chloro_pred'].sel(time=slice(d1_train, d2_train))
    nrmse_map_train = np.sqrt(np.nanmean((pred_train - target_train) ** 2, axis=0)) / np.nanmean(target_train, axis=0)
    chloro_corr_train = xr.corr(target_train, pred_train, dim='time')

    # Testing Period
    target_test = y_test['chloro'].sel(time=slice(d1_test, d2_test))
    pred_test = y_pred['chloro_pred'].sel(time=slice(d1_test, d2_test))
    nrmse_map_test = np.sqrt(np.nanmean((pred_test - target_test) ** 2, axis=0)) / np.nanmean(target_test, axis=0)
    chloro_corr_test = xr.corr(target_test, pred_test, dim='time')

    # Assign spatial metrics to y_test
    y_test = y_test.assign(nrmse_map=(('latitude', 'longitude'), nrmse_map))
    y_test = y_test.assign(nrmse_map_train=(('latitude', 'longitude'), nrmse_map_train))
    y_test = y_test.assign(nrmse_map_test=(('latitude', 'longitude'), nrmse_map_test))
    y_test = y_test.assign(chloro_corr=(('latitude', 'longitude'), chloro_corr.data))
    y_test = y_test.assign(chloro_corr_train=(('latitude', 'longitude'), chloro_corr_train.data))
    y_test = y_test.assign(chloro_corr_test=(('latitude', 'longitude'), chloro_corr_test.data))

    # Plot Spatial Metrics
    nrmse_levels = np.arange(0, 110, 10)   # 0–100, step 10
    nrmse_cmap = plt.cm.viridis
    nrmse_norm = BoundaryNorm(nrmse_levels, nrmse_cmap.N)
    
    corr_levels = np.arange(0, 1.1, 0.1)
    corr_cmap = plt.cm.viridis_r
    corr_norm = BoundaryNorm(corr_levels, corr_cmap.N)

    proj = ccrs.SouthPolarStereo()
    fig, axs = plt.subplots(nrows=2, ncols=3, figsize=(15, 9), dpi=100, subplot_kw={'projection': proj})
    axs = axs.flatten()

    # NRMSE maps
    (y_test.nrmse_map * 100).plot(ax=axs[0], transform=ccrs.PlateCarree(), cmap=nrmse_cmap, norm=nrmse_norm,
                                  cbar_kwargs={'ticks': nrmse_levels, 'label': 'NRMSE (%)', 'shrink': 0.6})
    axs[0].set_title(f'NRMSE (%) - Full Period ({d1_pred[:4]}–{d2_pred[:4]})', pad=20)
    antarctic_map(axs[0])
    axs[0].text(-0.05, 1.05, 'a)', transform=axs[0].transAxes, fontsize=14, fontweight='bold', va='top')
    
    (y_test.nrmse_map_train * 100).plot(ax=axs[1], transform=ccrs.PlateCarree(), cmap=nrmse_cmap, norm=nrmse_norm,
                                        cbar_kwargs={'ticks': nrmse_levels, 'label': 'NRMSE (%)', 'shrink': 0.6})
    axs[1].set_title(f'NRMSE (%) - Train ({d1_train[:4]}–{d2_train[:4]})', pad=20)
    antarctic_map(axs[1])
    axs[1].text(-0.05, 1.05, 'b)', transform=axs[1].transAxes, fontsize=14, fontweight='bold', va='top')
    
    (y_test.nrmse_map_test * 100).plot(ax=axs[2], transform=ccrs.PlateCarree(), cmap=nrmse_cmap, norm=nrmse_norm,
                                       cbar_kwargs={'ticks': nrmse_levels, 'label': 'NRMSE (%)', 'shrink': 0.6})
    axs[2].set_title(f'NRMSE (%) - Test ({d1_test[:4]}–{d2_test[:4]})', pad=20)
    antarctic_map(axs[2])
    axs[2].text(-0.05, 1.05, 'c)', transform=axs[2].transAxes, fontsize=14, fontweight='bold', va='top')
    
    # Correlation maps
    y_test.chloro_corr.plot(ax=axs[3], transform=ccrs.PlateCarree(), cmap=corr_cmap, norm=corr_norm,
                            cbar_kwargs={'ticks': corr_levels, 'label': 'Correlation', 'shrink': 0.6})
    axs[3].set_title(f'Correlation - Full Period ({d1_pred[:4]}–{d2_pred[:4]})', pad=20)
    antarctic_map(axs[3])
    axs[3].text(-0.05, 1.05, 'd)', transform=axs[3].transAxes, fontsize=14, fontweight='bold', va='top')
    
    y_test.chloro_corr_train.plot(ax=axs[4], transform=ccrs.PlateCarree(), cmap=corr_cmap, norm=corr_norm,
                                  cbar_kwargs={'ticks': corr_levels, 'label': 'Correlation', 'shrink': 0.6})
    axs[4].set_title(f'Correlation - Train ({d1_train[:4]}–{d2_train[:4]})', pad=20)
    antarctic_map(axs[4])
    axs[4].text(-0.05, 1.05, 'e)', transform=axs[4].transAxes, fontsize=14, fontweight='bold', va='top')
    
    y_test.chloro_corr_test.plot(ax=axs[5], transform=ccrs.PlateCarree(), cmap=corr_cmap, norm=corr_norm,
                                 cbar_kwargs={'ticks': corr_levels, 'label': 'Correlation', 'shrink': 0.6})
    axs[5].set_title(f'Correlation - Test ({d1_test[:4]}–{d2_test[:4]})', pad=20)
    antarctic_map(axs[5])
    axs[5].text(-0.05, 1.05, 'f)', transform=axs[5].transAxes, fontsize=14, fontweight='bold', va='top')
    
    plt.rcParams['font.family'] = 'serif'
    plt.tight_layout()
    plt.savefig(log + 'Spatial_metrics.png', dpi=300, bbox_inches="tight")  # Higher DPI for publication
    plt.close()

    # Time-Averaged Input Variables
    ds_sel = ds_input.sel(time=slice(d1_test, d2_test))
    ds_avg = ds_sel[['sst', 'mlotst', 'wind_speed', 'sla', 'par']].mean(dim='time')
    fig, axs = plt.subplots(3, 2, figsize=(12, 15), subplot_kw={'projection': ccrs.SouthPolarStereo()})
    axs = axs.flatten()
    var_list = ['sst', 'mlotst', 'wind_speed', 'sla', 'par']
    titles = ['SST (°C)', 'MLD (m)', 'Wind Speed (m/s)', 'SLA (m)', 'PAR (Einstein m⁻² d⁻¹)']
    cmap_list = ['viridis', 'Blues', 'plasma', 'RdBu_r', 'YlGn']
    for i, var in enumerate(var_list):
        antarctic_map(axs[i])
        im = axs[i].pcolormesh(
            ds_input.longitude, ds_input.latitude, ds_avg[var],
            transform=ccrs.PlateCarree(),
            cmap=cmap_list[i]
        )
        axs[i].set_title(f"{titles[i]} ({d1_test[:4]}–{d2_test[:4]})", fontsize=12, pad=20)
        plt.colorbar(im, ax=axs[i], shrink=0.7, orientation='vertical', pad=0.05)
    axs[-1].axis('off')
    plt.tight_layout()
    plt.savefig(log + 'Input_vars_avg.png', dpi=100, bbox_inches="tight")
    plt.close()
    # Seasonal Climatology Maps
    seasons = ['JFM', 'AMJ', 'JAS', 'OND']
    diff_cmap = cmocean.cm.balance
    diff_vmin, diff_vmax = -0.5, 0.5
    periods = [
        ('full', d1_pred, d2_pred, 'Chloro_seas_full.png'),
        ('train', d1_train, d2_train, 'Chloro_seas_train.png'),
        ('test', d1_test, d2_test, 'Chloro_seas_test.png')
    ]

    for period_name, d1, d2, fname in periods:
        sat_chl = y_test.chloro.sel(time=slice(d1, d2))
        pred_chl = y_pred.chloro_pred.sel(time=slice(d1, d2))
        
        # Compute seasonal climatologies
        sat_chl_seas = month_to_season(sat_chl, seasons)
        pred_chl_seas = month_to_season(pred_chl, seasons)
        sat_chl_seas_mean = sat_chl_seas.mean(dim='year')
        pred_chl_seas_mean = pred_chl_seas.mean(dim='year')
        
        # Create 4x3 panel plot
        fig, axs = plt.subplots(nrows=4, ncols=3, figsize=(18, 24), dpi=100,
                                subplot_kw={'projection': ccrs.SouthPolarStereo()})
        plt.subplots_adjust(hspace=0.1, wspace=0.03)
        
        for i, season in enumerate(seasons):
            # Satellite CHL
            antarctic_map(axs[i, 0])
            sat_chl_seas_mean.sel(season=season).plot(
                ax=axs[i, 0], cmap=cmap, norm=norm, transform=ccrs.PlateCarree(),
                cbar_kwargs={"orientation": "horizontal", "pad": 0.05, "shrink": 0.8, "label": "Chl-a Sat (mg m⁻³)"}
            )
            axs[i, 0].set_title(f"Satellite Chl-a Mean ({d1[:4]}–{d2[:4]}) - {season}", pad=20)
            
            # Predicted CHL
            antarctic_map(axs[i, 1])
            pred_chl_seas_mean.sel(season=season).plot(
                ax=axs[i, 1], cmap=cmap, norm=norm, transform=ccrs.PlateCarree(),
                cbar_kwargs={"orientation": "horizontal", "pad": 0.05, "shrink": 0.8, "label": "Chl-a Pred (mg m⁻³)"}
            )
            axs[i, 1].set_title(f"Predicted Chl-a Mean ({d1[:4]}–{d2[:4]}) - {season}", pad=20)
            
            # Difference (Pred - Sat)
            antarctic_map(axs[i, 2])
            (pred_chl_seas_mean.sel(season=season) - sat_chl_seas_mean.sel(season=season)).plot(
                ax=axs[i, 2], cmap=diff_cmap, vmin=diff_vmin, vmax=diff_vmax,
                transform=ccrs.PlateCarree(),
                cbar_kwargs={"orientation": "horizontal", "pad": 0.05, "shrink": 0.8, "label": "Chl-a Diff (Pred - Sat)"}
            )
            axs[i, 2].set_title(f"Difference (Pred - Sat) - {season}", pad=20)
        
        plt.tight_layout()
        plt.savefig(log + fname, dpi=100, bbox_inches="tight")
        plt.close()
    
    # Hovmöller Plots for Specified Basins
    sat_chl = y_test.chloro.sel(time=slice(d1_pred, d2_pred))
    pred_chl = y_pred.chloro_pred.sel(time=slice(d1_pred, d2_pred))
    
    # Debug: Check data for Hovmöller
    print(f"Hovmöller input: sat_chl shape {sat_chl.shape}, pred_chl shape {pred_chl.shape}")
    print(f"sat_chl longitude range: {sat_chl.longitude.min().values} to {sat_chl.longitude.max().values}")
    print(f"pred_chl longitude range: {pred_chl.longitude.min().values} to {pred_chl.longitude.max().values}")
    
    # Define basins and longitudes
    basins = [
        (72, 'E', 'Indian'),
        (-40, 'W', 'Atlantic'),
        (-150, 'W', 'Pacific')
    ]
    
    # Set color limits for difference
    diff_min, diff_max = -0.5, 0.5
    
    # Loop over basins for Hovmöller plots
    for lon, di, basin in basins:
        # Extract Hovmöller slices
        sat_1d = sat_chl.sel(longitude=lon, method='nearest')
        pred_1d = pred_chl.sel(longitude=lon, method='nearest')
    
        # Debug: Check shapes
        print(f"Hovmöller {basin} at {lon}°{di}: sat_1d shape {sat_1d.shape}, pred_1d shape {pred_1d.shape}")
    
        # Difference
        diff = pred_1d - sat_1d
    
        # Create 3-panel Hovmöller plot
        fig, ax = plt.subplots(nrows=1, ncols=3, figsize=(24, 10), dpi=100, constrained_layout=True)
    
        # Panel 1: Satellite CHL
        pcm1 = ax[0].pcolormesh(
            sat_1d.latitude, sat_1d.time, sat_1d,
            cmap=cmap, norm=norm, shading='auto'
        )
        ax[0].set_title(f"Satellite CHL at {lon}°{di} ({basin})")
        ax[0].set_ylabel("Time")
        ax[0].set_xlabel("Latitude")
        fig.colorbar(pcm1, ax=ax[0], orientation='vertical', pad=0.02, label='mg/m³')
    
        # Panel 2: Predicted CHL
        pcm2 = ax[1].pcolormesh(
            pred_1d.latitude, pred_1d.time, pred_1d,
            cmap=cmap, norm=norm, shading='auto'
        )
        ax[1].set_title(f"Predicted CHL at {lon}°{di} ({basin})")
        ax[1].set_xlabel("Latitude")
        fig.colorbar(pcm2, ax=ax[1], orientation='vertical', pad=0.02, label='mg/m³')
    
        # Panel 3: Difference
        pcm3 = ax[2].pcolormesh(
            diff.latitude, diff.time, diff,
            cmap=cmocean.cm.balance, vmin=diff_min, vmax=diff_max, shading='auto'
        )
        ax[2].set_title("CHL Difference (Pred - Sat)")
        ax[2].set_xlabel("Latitude")
        fig.colorbar(pcm3, ax=ax[2], orientation='vertical', pad=0.02, label='mg/m³')
    
        for axis in ax:
            axis.grid(True, linestyle='--', color='gray', linewidth=0.5)
    
        # Save plot
        plt.savefig(log + f'Hovmoller_{basin}.png', dpi=100, bbox_inches="tight")
        plt.close()


def prediction_shuffled(ds_input, ds_out, model, log, d1_test, d2_test, Xm, Xstd, Cm, Cstd, var_input):
    """
    Predict chlorophyll with one shuffled input variable to assess permutation importance.
    Saves scalar metrics and map-level differences, and generates importance plots.
    """
    # === Setup ===
    torch.cuda.empty_cache()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    for var_shuffle in var_input:
        pred_dir = os.path.join(log + 'Chloro_pred', var_shuffle)
        os.makedirs(pred_dir, exist_ok=True)

        model.load_state_dict(torch.load(log + 'model.pt',map_location=torch.device('cpu')))    
        model.eval()

        # === Prepare test input and shuffle the selected variable ===
        x_test = ds_input.sel(time=slice(d1_test, d2_test)).load()
        x_test = x_test.fillna(0)
        x_scaled = (x_test - Xm) / Xstd
        data_copy = np.copy(x_scaled[var_shuffle].data)
        data_flat = data_copy.flatten()
        data_flat = data_flat[~np.isnan(data_flat)]
        np.random.shuffle(data_flat)
        # Create a mask for non-NaN values
        mask = np.isnan(data_copy)
        mask = ~mask
        data_copy[mask == 1] = data_flat
        
        # Add the shuffled variable to the dataset with a new name
        x_scaled = x_scaled.assign(variables={
            var_shuffle + '_shuffle': (('time', 'latitude', 'longitude'), data_copy)
        })
    
        # ----- PREPARE INPUT ARRAY FOR MODEL -----
        # Create a numpy array for input data with the shuffled variable
        n_channel = len(var_input)
        X_scaled = np.zeros([
            x_scaled.time.size,
            x_scaled.latitude.size,
            x_scaled.longitude.size,
            n_channel
        ], dtype='float32')
        
        # Fill the array with input variables, using the shuffled version when appropriate
        for i, v in zip(np.arange(n_channel), var_input):
            if var_shuffle in v:
                # Use the shuffled version for the current variable being tested
                X_scaled[:,:,:,i] = x_scaled[v + '_shuffle'].data.astype('float32')
            else:
                # Use the original version for all other variables
                X_scaled[:,:,:,i] = x_scaled[v].data.astype('float32')
                
         # ----- GENERATE PREDICTIONS WITH SHUFFLED INPUT -----
         # Process each time step individually
    
        # Process each time step individually
        for i in np.arange(0, len(x_test.time)):
            # Prepare a single time step batch
            X_batch = np.expand_dims(X_scaled[i,:,:,:], axis=0)
            
            # Set up data transformation and dataset for PyTorch
            transform = transforms.Compose([transforms.ToTensor()])
            dataset = Dataset_X(X=X_batch, transform=transform)
            test_loader = DataLoader(dataset, batch_size=1, sampler=None, num_workers=0)
            # Generate prediction
            for inputs in test_loader:
                inputs = inputs.to(device, dtype=torch.float)
                outputs = model(inputs).detach()
                chl = outputs.cpu().numpy().squeeze() 
                chl = chl * Cstd.compute().data + Cm.compute().data
                chl = np.exp(chl)
                
                y_pred = xr.Dataset(
                    data_vars={'chloro_pred': (('time', 'latitude', 'longitude'), np.expand_dims(chl, 0))},
                    coords={'time': np.atleast_1d(x_test.time.isel(time=i)),
                            'longitude': x_test.longitude,
                            'latitude': x_test.latitude})
                # Apply land mask (only keep ocean values)
                y_pred = y_pred.where(ds_input.mask == 1)
                out_file = os.path.join(pred_dir, f'Chloro_shuffle_{str(y_pred.time.data[0])[:10]}.nc')
                y_pred.to_netcdf(out_file)
                y_pred.close()

        # === Load true chloro values ===
        y_test = ds_out.sel(time=slice(d1_test, d2_test)).load()
        # Stack and drop NaN values for statistical calculations
        obs = y_test['chloro'].stack(n_prof=("longitude", "latitude", "time"))
        with dask.config.set(**{'array.slicing.split_large_chunks': False}):
            obs = obs.dropna(dim="n_prof", how="all")   
        obs = np.log(obs)
        obs = obs.where(~np.isinf(obs), other=-10) # Replace -inf values with -10 (for CanESM5 CMIP model)
        print(f"obs after stacking & cleaning: {obs.shape}")
        # === Original (non-shuffled) prediction metrics ===

        all_files = glob.glob(log +'Chloro_pred/Chloro_pred_*.nc')
        y_pred = xr.open_mfdataset(all_files).sel(time=slice(d1_test, d2_test)).load()
        y_pred= y_pred.assign_coords(time=pd.to_datetime(y_pred.time.dt.strftime('%Y-%m-01')))
        # Create mask for valid data (non-NaN in observed data)
        mask = np.isnan(y_test.chloro)
        mask = ~mask            
        y_pred = y_pred.where(mask == 1)
        print(f"y_pred shape AFTER masking: {y_pred.chloro_pred.shape}")
        # Stack and prepare predicted values for comparison
        pred = y_pred.chloro_pred.stack(n_prof=("longitude", "latitude", "time"))
        with dask.config.set(**{'array.slicing.split_large_chunks': False}):
            pred = pred.dropna(dim="n_prof", how="all")
        pred = np.log(pred)
        print(f"pred (original) after dropna: {pred.shape}")

        # === YOUR REQUESTED FILTER ===
        valid_log_mask = (~np.isinf(obs)) & (~np.isinf(pred))
        obs = obs.where(valid_log_mask, drop=True)
        pred = pred.where(valid_log_mask, drop=True)

        print(f"After valid_log_mask filter -> obs: {obs.shape}, pred: {pred.shape}")
        # Calculate regression statistics for original predictions
        reg = stats.linregress(obs, pred)
        slope_ref = reg.slope
        intercept_ref = reg.intercept
        rvalue = reg.rvalue
        r2_ref = (rvalue**2)
        rmse_ref = np.sqrt(((obs - pred) ** 2).mean()).compute().data
        mae_ref = np.abs((obs - pred)).mean().compute().data

        # Calculate spatial error metrics for original predictions
        target = y_test['chloro']
        pred = y_pred['chloro_pred']
        nrmse_map_ref = np.sqrt(np.nanmean(np.square(pred-target), 0)) / (np.nanmean(target, 0))
        corr_map_ref = xr.corr(target, pred, dim='time')
        # ----- COMPUTE METRICS FOR SHUFFLED PREDICTIONS -----
        # Load the predictions made with the shuffled variable
        y_pred = xr.open_mfdataset(f'{pred_dir}/Chloro_shuffle_*.nc').sel(time=slice(d1_test, d2_test)).load()
        y_pred = y_pred.assign_coords(time=pd.to_datetime(y_pred.time.dt.strftime('%Y-%m-01')))
        # Apply same mask as for original predictions
        mask = np.isnan(y_test.chloro)
        mask = ~mask            
        y_pred = y_pred.where(mask == 1)
        # Stack and prepare predicted values for shuffled data
        pred = y_pred['chloro_pred'].stack(n_prof=("longitude", "latitude", "time"))
        with dask.config.set(**{'array.slicing.split_large_chunks': False}):
            pred = pred.dropna(dim="n_prof", how="all")
        pred = np.log(pred)
        print(f"Shuffled pred before log filter: {pred.shape}")
        # Apply same filter for shuffled
        valid_log_mask = (~np.isinf(obs)) & (~np.isinf(pred))
        obs_shuf = obs.where(valid_log_mask, drop=True)
        pred_shuf = pred.where(valid_log_mask, drop=True)
        # Calculate regression statistics for shuffled predictions
        reg = stats.linregress(obs, pred)
        slope = reg.slope
        intercept = reg.intercept
        rvalue = reg.rvalue
        r2 = (rvalue**2)
        rmse = np.sqrt(((obs - pred) ** 2).mean()).compute().data
        mae = np.abs((obs - pred)).mean().compute().data

        # Calculate spatial error metrics for shuffled predictions
        target = y_test['chloro']
        pred = y_pred['chloro_pred']
        nrmse_map = np.sqrt(np.nanmean(np.square(pred-target), 0)) / (np.nanmean(target, 0))
        corr_map = xr.corr(target, pred, dim='time')

        # === Save metric differences ===
        diff_dir = os.path.join(log +'Permutation_feature_importance')
        os.makedirs(diff_dir, exist_ok=True)
        
        # Calculate differences in scalar metrics
        slope_diff = slope - slope_ref
        r2_diff = r2 - r2_ref 
        rmse_diff = rmse - rmse_ref
        mae_diff = mae - mae_ref
    
        df = pd.DataFrame(
            [r2_diff, rmse_diff, mae_diff, slope_diff], 
            columns=[f"{var_shuffle} ,difference of metric ({d1_test} to {d2_test})"],
            index=["R$^{2}$ diff", "RMSE diff", "MAE diff", "Regression Slope diff"]
        )
        df.to_csv(os.path.join(diff_dir, f'Shuffle_{var_shuffle}.csv'))
    
        # Calculate differences in spatial metrics
        nrmse_map_diff = nrmse_map - nrmse_map_ref
        corr_map_diff = corr_map = corr_map_ref

        # Create dataset for spatial differences and save to NetCDF
        shuffle_map = y_test
        shuffle_map = shuffle_map.drop_vars(list(shuffle_map.data_vars))
        shuffle_map = shuffle_map.assign(variables={
            "nrmse_map_diff_" + str(var_shuffle): (('latitude', 'longitude'), nrmse_map_diff.data)
        })
        shuffle_map = shuffle_map.assign(variables={
            "corr_map_diff_" + str(var_shuffle): (('latitude', 'longitude'), corr_map_diff.data)
        })

        shuffle_map.to_netcdf(os.path.join(diff_dir, f'Shuffle_maps_{var_shuffle}.nc'))
    
        print(f"{var_shuffle} shuffled and chloro reconstructed for {d1_test} to {d2_test}.")

    # === Plot Relative Importance (Bar Chart) ===
    csv_files = glob.glob(os.path.join(diff_dir, 'Shuffle_*.csv'))
    dfs = []
    for file in csv_files:
        df = pd.read_csv(file, index_col=0)
        dfs.append(df)

    # Combine all metric differences into one dataframe
    combined_df = pd.concat(dfs, axis=1)
    
    # Normalize to get percentage of importance
    normalized_df = combined_df.apply(lambda row: row / row.sum() * 100, axis=1)
    
    n_plots = len(normalized_df)
    ncols = 2  # Number of columns in subplot grid
    nrows = math.ceil(n_plots / ncols)  # Automatically determine rows
    
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(6 * ncols, 4 * nrows))
    
    # Flatten axes array for easy 1D indexing
    axes = axes.flatten()
    
    for i, (index, row) in enumerate(normalized_df.iterrows()):
        ax = axes[i]
        sorted_row = row.sort_values(ascending=False)
        labels = [label.split()[0] for label in sorted_row.index]
        ax.bar(labels, sorted_row.values)
        ax.set_ylabel('Percentage')
        ax.set_title(index)
    
    # Turn off any unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(diff_dir, 'Relative_importance.png'))

    # === Plot Relative Importance Maps ===
    ds = xr.open_mfdataset(os.path.join(diff_dir, 'Shuffle_maps_*.nc'))

    # Identify variables to normalize and plot
    var_to_normalize = [var for var in ds.data_vars if var.startswith("nrmse_map_diff_")]
    
    # Normalize by total importance sum across variables
    Var_mat = np.zeros([ds.latitude.size,
                           ds.longitude.size,
                           8], dtype='float32')

    i = 0
    for v in var_to_normalize:
        Var_mat[:,:,i] = np.abs(ds[v]).data.astype('float32')
        i+=1
    Var_sum = np.sum(Var_mat, axis=-1)
    ds = ds.assign(variables={'var_sum': (('latitude', 'longitude'), Var_sum)})

    #NMRSE normalization
    for var_name in var_to_normalize:
        normalized_var = (np.abs(ds[var_name]) / ds['var_sum']) * 100
        ds[var_name] = normalized_var

    #Plot maps
    sum_values = []
    for var in var_to_normalize:
        sum_value = ds[var].sum().values
        sum_values.append(sum_value)
    index_order = np.argsort(sum_values)[::-1]
    
    # === Prepare dynamic subplot layout ===
    n_maps = len(var_to_normalize)
    ncols = 2  # adjust if needed
    nrows = math.ceil(n_maps / ncols)
    
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, 
                             figsize=(6 * ncols, 5 * nrows), 
                             subplot_kw={'projection': ccrs.SouthPolarStereo()}) # Set a Cartopy projection
    
    axes = axes.flatten()
    var_input_ordered = [var_to_normalize[i] for i in index_order]
    for var, ax in zip(var_input_ordered, axes.flatten()):
        ds[var].plot(ax=ax,vmin = 0,cmap = 'Spectral_r', transform=ccrs.PlateCarree())
        antarctic_map(ax)
        ax.set_title(var, pad=20)
        ax.set_xlabel(None)
        ax.set_ylabel(None)
    
    # Turn off any unused subplots
    for j in range(len(var_input_ordered), len(axes)):
        axes[j].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(diff_dir, 'Relative_importance_map.png'))

            