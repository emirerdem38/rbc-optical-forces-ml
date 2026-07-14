function [z_up] = RBC_profile(C0,C1,C2,rho,R0)
%RBC_agnese Summary of this function goes here
%   Detailed explanation goes here


rho_rescaled = rho/R0;

z2_up = (1-(rho_rescaled).^2).*(C0+C1*(rho_rescaled).^2+C2*(rho_rescaled).^4);

z2_up(z2_up<0)=0;

z_up = sqrt(z2_up);

end