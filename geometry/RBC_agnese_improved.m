% RBC esperimento Agnese

clear all;
close all;
clc;

dl = 1e-3; % this sets (somehow) the precision with respect to the unit (1)


radius_RBC = 3.91;
thickness_center_RBC = 0.81;
thickness_max_RBC = 2.52;
radius_max_thickness_RBC = 2.76;

[C0, C1, C2] = from_RBC_param_find_Cs(radius_RBC,thickness_center_RBC,thickness_max_RBC,radius_max_thickness_RBC);

% article
% C0 = 0.1036;
% C1 = 3.6700;
% C2 = -0.7595;

% % Emir
% C0 = 0.81;
% C1 = 7.83;
% C2 = -4.39;

C0
C1
C2

R0 = 3.91;   % I think of these parameters as in microns

n_profile = round(R0/dl);

rho = (0:1:n_profile)/n_profile*R0;

[z_up] = RBC_profile(C0,C1,C2,rho,R0);

z_max = max(z_up);

z_pos = 1.5*z_max;
z_neg = -1.5*z_max;



%% choose a point and a vector, find intersection points


% x0 = 0.7*R0;
% y0 = 0.25*R0;
% y0 = -R0;
x0 = 0;
y0 = 0;
z0 = 0.55*thickness_center_RBC;
P0 = [x0; y0; z0];

phi0 = -0.7*pi;


list_fractions = 0:0.15:1;
list_theta0 = list_fractions*pi;

for ntrial = 1:numel(list_theta0)

    theta0 = list_theta0(ntrial);

    u = [sin(theta0)*cos(phi0); sin(theta0)*sin(phi0); cos(theta0)];


    %% find t1 and t2 (t of points on planes z=z_neg and z=z_pos)

    if cos(theta0)==0
        error('Choose theta0 such that cos(theta0) is nonzero.\n');
    end

    t1 = (z_neg-z0)/cos(theta0);
    t2 = (z_pos-z0)/cos(theta0);

    % new begin
    x1 = x0+t1*u(1);
    y1 = y0+t1*u(2);
    z1 = z0+t1*u(3);

    P1 = [x1; y1; z1];

    % new end
    x2 = x0+t2*u(1);
    y2 = y0+t2*u(2);
    z2 = z0+t2*u(3);

    P2 = [x2; y2; z2];

    t = t2-t1;
    n_ray = round(abs(t)/dl);

    if t>0
        t_ray = (0:1:n_ray)/n_ray*t;
    else
        t_ray = (0:1:n_ray)/(n_ray)*t;
    end

    xp_ray = x1+t_ray*u(1);
    yp_ray = y1+t_ray*u(2);
    zp_ray = z1+t_ray*u(3);



    t_interv = t_ray;

    O = [0; 0; 0];
    polar_axis = [0;0;1];

    [rho_ray,z_ray] = find_rho_z(P1,u,t_interv,O,polar_axis);




    %% now find intersections

    rho_line = (0:0.025:1)*R0;
    theta_line = (0:10:360)*pi/180;


    [rhocoo, thetacoo] = meshgrid(rho_line, theta_line);

    xcoo_r = rhocoo.*cos(thetacoo);
    ycoo_r = rhocoo.*sin(thetacoo);

    [zcoo_up] = RBC_profile(C0,C1,C2,rhocoo,R0);


    % figure;
    % hold on;
    % surf(xcoo_r, ycoo_r,zcoo_up,'LineWidth',0.25);
    % surf(xcoo_r, ycoo_r,-zcoo_up,'LineWidth',0.25);
    % plot3(xp_ray,yp_ray,zp_ray,'k','LineWidth',1);
    % hold off;
    % box on;
    % axis equal on;
    % drawnow;
    %
    %
    figure;
    hold on;
    plot(rho,z_up,'LineWidth',2);
    plot(rho,-z_up,'LineWidth',2);
    plot(rho_ray,z_ray,'LineWidth',2);
    hold off;
    box on;
    axis equal on;
    drawnow;



    %% trial in finding intersections

    i_ray_min = find(rho_ray==min(rho_ray));

    if numel(i_ray_min)==1
        if (i_ray_min>1) && (i_ray_min<numel(rho_ray))
            rho_ray_left = rho_ray(1:i_ray_min);
            z_ray_left = z_ray(1:i_ray_min);
            rho_ray_right = rho_ray(i_ray_min+1:end);
            z_ray_right = z_ray(i_ray_min+1:end);
        else
            if i_ray_min==1
                rho_ray_left = [];
                z_ray_left = [];
                rho_ray_right = rho_ray(1:end);
                z_ray_right = z_ray(1:end);
            end
            if i_ray_min==numel(rho_ray)
                rho_ray_right = [];
                z_ray_right = [];
                rho_ray_left = rho_ray(1:end);
                z_ray_left = z_ray(1:end);
            end
        end
    else
        if (i_ray_min(1)>1) && (i_ray_min(end)<numel(rho_ray))
            rho_ray_left = rho_ray(1:i_ray_min(1));
            z_ray_left = z_ray(1:i_ray_min(1));
            rho_ray_right = rho_ray(i_ray_min(end)+1:end);
            z_ray_right = z_ray(i_ray_min(end)+1:end);
        else
            if i_ray_min(1)==1
                rho_ray_left = [];
                z_ray_left = [];
                rho_ray_right = rho_ray(i_ray_min(end):end);
                z_ray_right = z_ray(i_ray_min(end):end);
            end
            if i_ray_min(end)==numel(rho_ray)
                rho_ray_right = [];
                z_ray_right = [];
                rho_ray_left = rho_ray(1:i_ray_min(1));
                z_ray_left = z_ray(1:i_ray_min(1));
            end
        end
    end



    %% intersection with positive values


    rho_profile = rho;
    z_profile = z_up;


    t_up = [];
    xi_up = [];
    yi_up = [];
    zi_up = [];

    if numel(rho_ray_left)>1
        [n_intersection, rho_intersection, z_intersection] = find_intersections(rho_profile,z_profile,rho_ray_left,z_ray_left);

        if n_intersection>0
            % figure;
            % hold on;
            % plot(rho_profile,z_profile,'b','LineWidth',0.5);
            % plot(rho_ray_left,z_ray_left,'r','LineWidth',0.5);
            % plot(rho_intersection,z_intersection,'.k','Markersize',20);
            % hold off;

            ti = (z_intersection-z1)/u(3);

            t_up = [t_up, ti];
            zi_up = [zi_up, z_intersection];
            xi_up = [xi_up, x1+ti*u(1)];
            yi_up = [yi_up, y1+ti*u(2)];
        end

    end


    if numel(rho_ray_right)>1
        [n_intersection, rho_intersection, z_intersection] = find_intersections(rho_profile,z_profile,rho_ray_right,z_ray_right);

        if n_intersection>0
            % figure;
            % hold on;
            % plot(rho_profile,z_profile,'b','LineWidth',0.5);
            % plot(rho_ray_right,z_ray_right,'r','LineWidth',0.5);
            % plot(rho_intersection,z_intersection,'.k','Markersize',20);
            % hold off;

            ti = (z_intersection-z1)/u(3);

            t_up = [t_up, ti];
            zi_up = [zi_up, z_intersection];
            xi_up = [xi_up, x1+ti*u(1)];
            yi_up = [yi_up, y1+ti*u(2)];
        end

    end

    rhoi_up = sqrt(xi_up.^2+yi_up.^2);




    %% intersection with negative values


    rho_profile = rho;
    z_profile = -z_up;



    t_do = [];
    xi_do = [];
    yi_do = [];
    zi_do = [];

    if numel(rho_ray_left)>1
        [n_intersection, rho_intersection, z_intersection] = find_intersections(rho_profile,z_profile,rho_ray_left,z_ray_left);

        if n_intersection>0
            % figure;
            % hold on;
            % plot(rho_profile,z_profile,'b','LineWidth',0.5);
            % plot(rho_ray_left,z_ray_left,'r','LineWidth',0.5);
            % plot(rho_intersection,z_intersection,'.k','Markersize',20);
            % hold off;

            ti = (z_intersection-z1)/u(3);

            t_do = [t_do, ti];
            zi_do = [zi_do, z_intersection];
            xi_do = [xi_do, x1+ti*u(1)];
            yi_do = [yi_do, y1+ti*u(2)];
        end

    end


    if numel(rho_ray_right)>1
        [n_intersection, rho_intersection, z_intersection] = find_intersections(rho_profile,z_profile,rho_ray_right,z_ray_right);

        if n_intersection>0
            % figure;
            % hold on;
            % plot(rho_profile,z_profile,'b','LineWidth',0.5);
            % plot(rho_ray_right,z_ray_right,'r','LineWidth',0.5);
            % plot(rho_intersection,z_intersection,'.k','Markersize',20);
            % hold off;

            ti = (z_intersection-z1)/u(3);

            t_do = [t_do, ti];
            zi_do = [zi_do, z_intersection];
            xi_do = [xi_do, x1+ti*u(1)];
            yi_do = [yi_do, y1+ti*u(2)];
        end

    end

    rhoi_do = sqrt(xi_do.^2+yi_do.^2);


    xi = [xi_do(:); xi_up(:)];
    yi = [yi_do(:); yi_up(:)];
    zi = [zi_do(:); zi_up(:)];
    rhoi = [rhoi_do(:); rhoi_up(:)];


    figure;
    hold on;
    surf(xcoo_r, ycoo_r,zcoo_up,'LineWidth',0.25);
    surf(xcoo_r, ycoo_r,-zcoo_up,'LineWidth',0.25);
    plot3(xp_ray,yp_ray,zp_ray,'k','LineWidth',1);
    plot3(xi_up,yi_up,zi_up,'.r','MarkerSize',16);
    plot3(xi_do,yi_do,zi_do,'.b','MarkerSize',16);
    hold off;
    box on;
    axis equal on;
    title(['$\theta_0=' num2str(list_fractions(ntrial),'%4.2f') '\pi\,{\rm rad}$'],'Interpreter','latex','FontSize',16);
    drawnow;


    figure;
    hold on;
    plot(rho,z_up,'LineWidth',2);
    plot(rho,-z_up,'LineWidth',2);
    plot(rho_ray,z_ray,'LineWidth',2);
    plot(rhoi_up,zi_up,'.r','MarkerSize',16);
    plot(rhoi_do,zi_do,'.b','MarkerSize',16);
    hold off;
    box on;
    axis equal on;
    title(['$\theta_0=' num2str(list_fractions(ntrial),'%4.2f') '\pi\,{\rm rad}$'],'Interpreter','latex','FontSize',16);
    drawnow;


    fprintf('----------------------- ntrial = %d\n',ntrial);
    for i=1:numel(xi)
        fprintf('\t  xi(%d)=%f  yi(%d)=%f  zi(%d)=%f  rhoi(%d)=%f\n',...
            i,xi(i),i,yi(i),i,zi(i),i,rhoi(i));
    end

end


