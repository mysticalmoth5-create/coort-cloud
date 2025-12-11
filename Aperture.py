#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import matplotlib.pyplot as plt
import scipy as sp
from scipy import stats as st
from astropy.io import fits
import sys
#sys.path.append('/content/drive/MyDrive/Coort Cloud/Shared Docs/Project 1')
#from aperE_v2 import aperE

from astropy.io import fits
from scipy.ndimage import rotate
from scipy.optimize import curve_fit

#importing our imshift and aperE funcs
def imshift(im,nr,nc):
  """Shifts an image by nr rows and nc columns
  (which can be either positive or negative)"""
  a,b=im.shape
  imr=np.zeros(im.shape)
  ir1 = max(0, -nr)
  ir2 = min(a, a-nr)
  it1 = max(0, -nc)
  it2 = min(b, b-nc)
  r1=max(0,nr)
  r2=min(a,nr+a)
  c1=max(0,nc)
  c2=min(b,nc+b)
  imr[r1:r2, c1:c2] = im[ir1:ir2, it1:it2]
  return imr

def aperE(im,
    col,row,
    rad1,rad2,
    ir1,ir2,
    or1,or2,
    Kccd,saturation=np.inf,
    plot=True,save_name="aperE.png",min=0,max=100):

    """
    Perform elliptical aperture photometry on a 2D image.

    The function measures the total flux of an object within an elliptical
    aperture and subtracts the background estimated from an elliptical annulus.
    Optionally, it can display and save a plot showing the apertures.

    Parameters
    ----------
    im : ndarray
        2D image array in ADU.
    col, row : float, float
        Center coordinates (x, y) of the target object in pixels.
    rad1, rad2 : float, float
        Semi-major and semi-minor axes of the target aperture.
    ir1, ir2 : float, float
        Inner semi-major and semi-minor axes of the sky annulus.
    or1, or2 : float, float
        Outer semi-major and semi-minor axes of the sky annulus.
    Kccd : float
        CCD gain in ADU per electron.
    saturation : float, optional
        Saturation level of the CCD. Defaults to infinity.
    plot : bool, optional
        Whether to generate a plot of the aperture and sky annulus. Defaults to True.
    save_name : str or bool, optional
        Filename for saving the plot. Set to False or 0 to disable saving. Defaults to saving plot as "aperE.png".

    Returns
    -------
    flx : float
        Total flux of the object in electrons.
    total_err : float
        Uncertainty in the measured flux.

    Notes
    -----
    Before using `aperE`, rotate the image so the major axis of the object
    is parallel or perpendicular to the x or y axis.

    Original MATLAB code by Professor Alberto Bolatto, edited by Alyssa Pagan, and
    translated to Python by ChongChong He, further edited by Orion Guiffreda.
    Revised by Yugadeep Kanaparthy to improve readability and error propagation.
    """

    # Aperture Photometry
    a, b = im.shape

    xx, yy = np.meshgrid(range(b), range(a))

    ixsrc = ((xx - col) / rad1) ** 2 + ((yy - row) / rad2) ** 2 <= 1  # returns a boolean array same size as the image where True is part of the target aperture

    ixsky = np.logical_and(
        (((xx - col) / or1) ** 2) + (((yy - row) / or2) ** 2) <= 1,
        (((xx - col) / ir1) ** 2) + (((yy - row) / ir2) ** 2) >= 1,
    )  # returns a boolean array same size as the image where True is part of the sky annulus and False is not.

    src_pixels = im[ixsrc]  # returns a 1D array of pixel values in ADUs of the target aperture pixels
    num_src = len(src_pixels)
    src_err = np.sqrt(
        np.abs(src_pixels) / Kccd
    )  # Poisson read noise. dividing by the Kccd converts ADU to electrons.

    sky_pixels = im[ixsky]  # returns a 1D array of pixel values of the sky annulus
    num_sky = len(sky_pixels)
    sky = np.median(sky_pixels)  # Median value of the sky annulus is taken as 'the' sky brightness. To be subtracted from source pixels.
    sky_err = np.sqrt(
        np.abs(sky_pixels * num_src / num_sky / Kccd)
    )  # Sky error normalized and scaled by the number of sky pixels in the target aperture, and then converted to electrons

    net_pixels = (src_pixels - sky)  # each src pixel is corrected by subtracting the median sky signal

    flx = np.sum(net_pixels) / Kccd  # final flux value of the source in electrons
    total_err = (
        np.sqrt(np.abs(np.sum(src_err**2)) + np.sum(sky_err**2)) / Kccd
    )  # final error through error propagation on the flx term.

    # Checking for saturated pixels
    issat = 0
    if np.max(src_pixels) > saturation:  # checks if any src pixel is saturated
        issat = 1

    fw = np.copy(or1)
    ix = np.where(
        np.logical_and(
            np.logical_and(
                np.logical_and(xx >= col - 2 * fw, xx <= col + 2 * fw),
                yy >= row - 2 * fw,
            ),
            yy <= row + 2 * fw,
        )
    )

    aa = np.sum(np.logical_and(xx[0, :] >= col - 2 * fw, xx[0, :] <= col + 2 * fw))
    bb = np.sum(np.logical_and(yy[:, 0] >= row - 2 * fw, yy[:, 0] <= row + 2 * fw))
    px = np.reshape(xx[ix], (bb, aa))
    py = np.reshape(yy[ix], (bb, aa))
    pz = np.reshape(im[ix], (bb, aa))

    # Plotting and saving
    if plot:
        plt.figure()
        fig = plt.imshow(
            pz, extent=[px[0, 0], px[0, -1], py[0, 0], py[-1, 0]], origin="lower",vmin = min,vmax = max
        ) # added the origin='lower' argument so that the y-axis is origin is at the bottom left, as is expected.
        plt.tight_layout()
        p = np.arange(360) * np.pi / 180
        xc = np.cos(p)
        yc = np.sin(p)
        plt.plot(col + rad1 * xc, row + rad2 * yc, "w")
        plt.plot(col + ir1 * xc, row + ir2 * yc, "r")
        plt.plot(col + or1 * xc, row + or2 * yc, "r")
        plt.colorbar(fig,fraction=0.046,pad=0.04)

        if issat:
            plt.text(
                col,
                row,
                "CHECK SATURATION",
                ha="center",
                color="w",
                va="top",
                fontweight="bold",
            )
            print("At the peak this source has {:0.0f} counts.".format(max(src_pixels)))
            print("Judging by the number of counts, if this is a single exposure the")
            print("source is likely to be saturated. If this is the coadding of many")
            print(
                "short exposures, check in one of them to see if this message appears."
            )
            print("If it does, you need to flag the source as bad in this output file.")
            plt.tight_layout()

        if save_name:
            plt.savefig(save_name)
            print(f"Plot saved as: {save_name}")

    return flx, total_err

get_ipython().system("ls '/content/drive/MyDrive/Coort Cloud/Shared Docs/Project 1/Science Data'")


# In[2]:


#Accessing NGC6946 files, convention is filter then date taken 
HA1003 = fits.open('Science Data/science_ha_1003.fits')[0].data
HA1003 = np.flip(HA1003, axis = (0,1))
HA1009 = fits.open('Science Data/science_ha_1009.fits')[0].data
SI1003 = fits.open('Science Data/science_i_1003.fits')[0].data
SI1009 = fits.open('Science Data/science_i_1009.fits')[0].data


# In[3]:


#Rotating and shifting our H alpha images
rot1009 = rotate(HA1009, -5.5, reshape=False)
shift1003 = imshift(HA1003, 180, 0)

HA = shift1003 + rot1009

#Stacked plot of shifted img + rotated img
plt.figure(figsize=[6,6])
fig = plt.imshow(HA,vmin=55,vmax=90,cmap='plasma')
plt.colorbar(fig,fraction=0.046,pad=0.04)

#Shift plot
plt.figure(figsize=[6,6])
fig1 = plt.imshow(shift1003,vmin=25,vmax=45,cmap='plasma')
plt.colorbar(fig1,fraction=0.046,pad=0.04)

#Rotated plot
plt.figure(figsize=[6,6])
fig2 = plt.imshow(rot1009,vmin=30,vmax=50,cmap='plasma')
plt.colorbar(fig2,fraction=0.046,pad=0.04)
plt.xlim(2500,3700)
plt.ylim(1500,3000)


# In[4]:


#Rotating and shifting our Sloan i' images
rot1009 = rotate(SI1009, -18, reshape=False)
shift1003 = imshift(SI1003, 120, 0)

SI = shift1003 + rot1009

#Stacked plot of shifted img + rotated img
plt.figure(figsize=[6,6])
fig = plt.imshow(SI,vmin=800,vmax=950,cmap='plasma')
plt.colorbar(fig,fraction=0.046,pad=0.04)

#Shifted plot
plt.figure(figsize=[6,6])
fig1 = plt.imshow(shift1003,vmin=400,vmax=475,cmap='plasma')
plt.colorbar(fig1,fraction=0.046,pad=0.04)

#Rotated plot
plt.figure(figsize=[6,6])
fig2 = plt.imshow(rot1009,vmin=400,vmax=475,cmap='plasma')
plt.colorbar(fig2,fraction=0.046,pad=0.04)
plt.xlim(2500,3700)
plt.ylim(1500,3000)


# In[7]:


#Making an analysis function for both datasets
def analysis(dat,xcoord,ycoord,gain,QE,minimum,maximum,noisecut):

    #~3m30s ex time

  #Test annulus definition
  inn = 1200
  out = 2200
  
  #QE correction
  dat = dat/QE

  #Setting our arrays for AperE
  aperture = np.array([])
  flux = np.array([])
  error = np.array([])
  SNR = np.array([])

  #Getting data on the range of fluxes
  for i in np.arange(1, 1000, 10):
    flx, err = aperE(dat, xcoord, ycoord, i, i, inn, inn, out, out, gain,saturation=np.inf,plot=False)

    aperture = np.append(aperture,i)
    flux = np.append(flux,flx)
    error = np.append(error,err)
    SNR = np.append(SNR,flx/err)

  #Flux plot
  plt.figure()
  plt.scatter(aperture,flux,label='Flux (counts)')
  plt.xlabel('Aperture Radius (pixels)')
  plt.ylabel('Flux')
  plt.legend()
  plt.show()

  #Error plot
  plt.figure()
  plt.scatter(aperture,error,label='Error (counts)')
  plt.xlabel('Aperture Radius (pixels)')
  plt.ylabel('Error')
  plt.legend()
  plt.show()
  
  #SNR plots
  plt.figure(figsize=(10,5))
  plt.scatter(aperture,SNR,label='SNR')
  plt.axvline(x=np.argmax(SNR)*10, color='r', linestyle='--', label='Selected Aperture')
  plt.xlabel('Aperture Radius (pixels)')
  plt.ylabel('SNR')
  plt.legend()
  plt.show()

  #Aperture size
  A_SI1003 = np.argmax(SNR)*10

  #Assigning flux and error
  flx, err = aperE(dat, xcoord, ycoord, A_SI1003, A_SI1003, A_SI1003*(5/2), A_SI1003*(5/2), A_SI1003*(7/2), A_SI1003*(7/2), gain,saturation=np.inf,plot=True,min=minimum,max=maximum)
  flx = flx
  err = err
  
  #Instrumental magnitudes (vestigial)
  m = -2.5*np.log10(flx/300)
    
  #Creating flux density array
  fluxdens_unnorm = np.array([])
  apertureNew = np.array([])

  #Varying over aperture to get a density array
  for i in np.arange(1, np.size(flux)):
      fluxdens_unnorm = np.append(fluxdens_unnorm,(flux[i]-flux[i-1])/(np.pi*(aperture[i]**2-aperture[i-1]**2)))
      apertureNew = np.append(apertureNew,aperture[i])

  fluxdens = fluxdens_unnorm

  #Flux density plot
  plt.figure()
  plt.scatter(apertureNew,fluxdens,label='flux density', s=15)  
  plt.xlabel('Aperture Radius (pixels)')
  plt.ylabel('Flux per pixel')
  plt.legend()
  plt.show()

  N_cnts = np.sum(fluxdens_unnorm)
  sigma_err = np.sqrt(np.abs(fluxdens_unnorm))/N_cnts
  sigma_err[sigma_err == 0] = np.median(sigma_err[sigma_err > 0])

  #Determining background error
  sigma = np.sqrt(np.mean(fluxdens_unnorm[noisecut:100]))
    
  #Identifying the indices where our data lines up with the sigma points defined
  indices = np.max(np.where(fluxdens_unnorm[:noisecut] == min(fluxdens_unnorm[:noisecut], key=lambda x: abs(x - 3*sigma))))
  index_upper = np.max(np.where(fluxdens_unnorm[:noisecut] == min(fluxdens_unnorm[:noisecut], key=lambda x: abs(x - 2*sigma))))
  index_lower = np.max(np.where(fluxdens_unnorm[:noisecut] == min(fluxdens_unnorm[:noisecut], key=lambda x: abs(x - 4*sigma))))

  #plotting flux density alongside our sigmas and error bounds
  plt.figure()
  plt.errorbar(apertureNew, fluxdens_unnorm, yerr=sigma_err,color='k',fmt='.', label='Data')
  plt.axhline(y=3*sigma, color='m', linestyle='--', label='y = 3σ Background flux')
  plt.axvline(x=indices*10, color='r', linestyle='--', label='x = Apparent Size')
  plt.axvline(x=index_upper*10, color='g', linestyle='--', label='x = Upper error bound')
  plt.axhline(y=2*sigma, color='y', linestyle='--', label='y = 2σ Background flux')
  plt.axvline(x=index_lower*10, color='b', linestyle='--', label='x = Lower error bound')
  plt.axhline(y=4*sigma, color='c', linestyle='--', label='y = 4σ Background flux')
  plt.xlabel('Aperture Radius (px)')
  plt.ylabel('Flux per pixel')
  plt.legend()
  plt.tight_layout()
  plt.show()
    
  #Determining size
  size = indices*10
  size_err = (np.max(index_upper)-np.max(index_lower)/2)  

  #Final output
  print('The used aperture size was a radius of', A_SI1003 ,'pixels')
  print('The object has a flux of',flx,'counts with an error of ',err,'counts.')
  print('The object has a instrumental magnitude of',m)
  print('The object has a radius of',size,'pixels with an error of',size_err,'pixels')
    


# In[9]:


#Running analysis for H-alpha
analysis(HA,3140,2145,1/0.243,0.35,55/0.35,95/0.35,70)


# In[10]:


#Running analysis for sloan-i'
analysis(SI,3124,2145,1/0.243,0.6,750/0.6,950/0.6,60)

